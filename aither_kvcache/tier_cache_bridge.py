"""
TierCacheBridge -- Bridges ContextTierManager OODA actions to TQGPUCache
========================================================================

When the ContextTierManager promotes, demotes, or evicts memory across the
5 application-level tiers, the corresponding KV cache blocks in GPU VRAM
need to follow suit:

    ContextTierManager action          TQGPUCache operation
    --------------------------------   ----------------------------
    Promote to tier0 / tier1           warm_blocks() DDR5 -> VRAM
    Demote from tier0 / tier1          spill_blocks() VRAM -> DDR5
    Evict from tier1                   remove metadata (reclaimable)

The bridge also listens to ContextSpillover events (content leaving the
system prompt) and spills the corresponding KV cache blocks to DDR5.

This module is PASSIVE -- it responds to events from the tier manager and
spillover system. It never drives tier decisions itself, though it can
suggest threshold adjustments based on DDR5 capacity via
suggest_tier_adjustments().

Integration:
    from lib.gpu.turboquant.tier_cache_bridge import get_tier_cache_bridge

    bridge = get_tier_cache_bridge()
    bridge.configure(tq_gpu_cache, block_metadata)
    bridge.hook_into_tier_manager(tier_manager)

Author: AitherZero
"""

import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger("aither.turboquant.tier_bridge")


# =============================================================================
# BLOCK METADATA TABLE
# =============================================================================

@dataclass
class BlockEntry:
    """Metadata for a set of KV cache blocks associated with a content key."""
    key: str
    block_indices: List[int] = field(default_factory=list)
    source_label: str = ""
    tenant: str = "platform"
    created_at: float = 0.0


class BlockMetadataTable:
    """Maps content keys and source labels to GPU block indices.

    Thread-safe lookup table that tracks which KV cache blocks correspond
    to which application-level content keys. The bridge uses this to
    translate tier manager actions (which reference content keys) into
    block-level GPU operations (which reference integer block indices).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_key: Dict[str, BlockEntry] = {}
        self._by_source: Dict[str, List[str]] = {}  # source_label -> [keys]

    def register_blocks(
        self,
        key: str,
        block_indices: List[int],
        source_label: str = "",
        tenant: str = "platform",
    ) -> None:
        """Register block indices for a content key.

        Args:
            key: Content key from the tier manager (e.g. "spillover:memories").
            block_indices: List of integer block indices in the TQGPUCache.
            source_label: Optional source label (e.g. "neuron context").
            tenant: Tenant slug for isolation.
        """
        import time

        with self._lock:
            entry = BlockEntry(
                key=key,
                block_indices=list(block_indices),
                source_label=source_label,
                tenant=tenant,
                created_at=time.time(),
            )
            self._by_key[key] = entry
            if source_label:
                self._by_source.setdefault(source_label, []).append(key)

    def get_blocks(self, key: str) -> List[int]:
        """Get block indices for a content key.

        Args:
            key: Content key to look up.

        Returns:
            List of block indices, or empty list if not found.
        """
        with self._lock:
            entry = self._by_key.get(key)
            return list(entry.block_indices) if entry else []

    def get_blocks_by_source(self, source_label: str) -> List[int]:
        """Get all block indices associated with a source label.

        Args:
            source_label: Source label (e.g. "neuron context", "memories").

        Returns:
            Deduplicated list of block indices across all keys for this source.
        """
        with self._lock:
            keys = self._by_source.get(source_label, [])
            indices: Set[int] = set()
            for k in keys:
                entry = self._by_key.get(k)
                if entry:
                    indices.update(entry.block_indices)
            return sorted(indices)

    def remove_blocks(self, key: str) -> List[int]:
        """Remove and return block indices for a content key.

        Args:
            key: Content key to remove.

        Returns:
            List of block indices that were removed, or empty list.
        """
        with self._lock:
            entry = self._by_key.pop(key, None)
            if not entry:
                return []
            # Clean up source label index
            if entry.source_label and entry.source_label in self._by_source:
                src_keys = self._by_source[entry.source_label]
                if key in src_keys:
                    src_keys.remove(key)
                if not src_keys:
                    del self._by_source[entry.source_label]
            return list(entry.block_indices)

    def count(self) -> int:
        """Return number of tracked content keys."""
        with self._lock:
            return len(self._by_key)

    def all_keys(self) -> List[str]:
        """Return all tracked content keys."""
        with self._lock:
            return list(self._by_key.keys())


# =============================================================================
# TIER CACHE BRIDGE
# =============================================================================

# Tiers that correspond to "hot" GPU content (system prompt / session cache).
_HOT_TIERS = frozenset({"tier0", "tier1"})


class TierCacheBridge:
    """Bridges ContextTierManager OODA actions to TQGPUCache block operations.

    This bridge is passive -- it reacts to tier manager actions and spillover
    events. It never initiates tier decisions.

    All methods degrade gracefully to no-ops when TQGPUCache or
    BlockMetadataTable are not available, so the bridge can be instantiated
    early in the boot sequence before GPU resources are allocated.

    Thread-safe: all mutable state is guarded by a lock.
    """

    def __init__(
        self,
        tq_gpu_cache: Optional[Any] = None,
        block_metadata: Optional[BlockMetadataTable] = None,
    ) -> None:
        """Initialize the bridge with optional GPU cache and metadata table.

        Args:
            tq_gpu_cache: A TQGPUCache instance (or None for deferred setup).
            block_metadata: A BlockMetadataTable instance (or None to create one).
        """
        self._lock = threading.Lock()
        self._tq_gpu_cache = tq_gpu_cache
        self._block_metadata = block_metadata or BlockMetadataTable()

        # Counters
        self._total_warms: int = 0
        self._total_spills: int = 0
        self._total_frees: int = 0
        self._bytes_warmed: int = 0
        self._bytes_spilled: int = 0

        # Track whether we have hooked into a tier manager
        self._hooked: bool = False

    def configure(
        self,
        tq_gpu_cache: Any,
        block_metadata: Optional[BlockMetadataTable] = None,
    ) -> None:
        """Set or update the TQGPUCache and BlockMetadataTable references.

        Can be called after __init__ when GPU resources become available.

        Args:
            tq_gpu_cache: A TQGPUCache instance.
            block_metadata: Optional BlockMetadataTable (keeps existing if None).
        """
        with self._lock:
            self._tq_gpu_cache = tq_gpu_cache
            if block_metadata is not None:
                self._block_metadata = block_metadata
        logger.info("TierCacheBridge configured with TQGPUCache")

    @property
    def block_metadata(self) -> BlockMetadataTable:
        """Access the block metadata table (read-only property)."""
        return self._block_metadata

    # =========================================================================
    # EVENT HANDLERS
    # =========================================================================

    def on_tier_action(self, action: Any) -> None:
        """Handle a ContextTierManager OODA action.

        Called by the tier manager (or the monkey-patched act() wrapper) after
        each action is executed. Translates the action into KV cache block
        operations.

        Args:
            action: An OODAAction instance from lib.cognitive.ContextTierManager.
                    Expected fields: action_type, key, from_tier, to_tier, tenant.
        """
        with self._lock:
            cache = self._tq_gpu_cache
            metadata = self._block_metadata

        if cache is None:
            return

        action_type = getattr(action, "action_type", None)
        key = getattr(action, "key", "")
        from_tier = getattr(action, "from_tier", "")
        to_tier = getattr(action, "to_tier", "")

        try:
            if action_type == "promote" and to_tier in _HOT_TIERS:
                self._handle_promote(cache, metadata, key)

            elif action_type == "demote" and from_tier in _HOT_TIERS:
                self._handle_demote(cache, metadata, key)

            elif action_type == "evict":
                self._handle_evict(metadata, key)

        except Exception as exc:
            logger.debug(
                "TierCacheBridge: error handling %s for key=%s: %s",
                action_type, key, exc,
            )

    def _handle_promote(
        self, cache: Any, metadata: BlockMetadataTable, key: str
    ) -> None:
        """Warm blocks from DDR5 to VRAM for a promotion event."""
        block_indices = metadata.get_blocks(key)
        if not block_indices:
            logger.debug("TierCacheBridge: no blocks found for promote key=%s", key)
            return

        try:
            import torch
            idx_tensor = torch.tensor(block_indices, dtype=torch.long)
            cache.warm_blocks(idx_tensor)
        except ImportError:
            # torch not available -- degrade gracefully
            return

        n = len(block_indices)
        bytes_moved = self._estimate_block_bytes(cache, n)
        with self._lock:
            self._total_warms += n
            self._bytes_warmed += bytes_moved

        # Notify KVCacheGraph of warm event
        self._emit_graph_warm(block_indices)
        logger.info("Warmed %d blocks for promotion: %s", n, key)

    def _handle_demote(
        self, cache: Any, metadata: BlockMetadataTable, key: str
    ) -> None:
        """Spill blocks from VRAM to DDR5 for a demotion event."""
        block_indices = metadata.get_blocks(key)
        if not block_indices:
            logger.debug("TierCacheBridge: no blocks found for demote key=%s", key)
            return

        try:
            import torch
            idx_tensor = torch.tensor(block_indices, dtype=torch.long)
            cache.spill_blocks(idx_tensor)
        except ImportError:
            return

        n = len(block_indices)
        bytes_moved = self._estimate_block_bytes(cache, n)
        with self._lock:
            self._total_spills += n
            self._bytes_spilled += bytes_moved

        # Notify KVCacheGraph of spill event
        self._emit_graph_spill(block_indices)
        logger.info("Spilled %d blocks for demotion: %s", n, key)

    def _handle_evict(self, metadata: BlockMetadataTable, key: str) -> None:
        """Free block metadata for an eviction event."""
        removed = metadata.remove_blocks(key)
        n = len(removed)
        if n > 0:
            with self._lock:
                self._total_frees += n
            logger.info("Freed %d blocks for eviction: %s", n, key)
        else:
            logger.debug("TierCacheBridge: no blocks to free for evict key=%s", key)

    def on_spillover(
        self,
        source_label: str,
        evicted_tokens: int,
        tenant_slug: str,
    ) -> None:
        """Handle a ContextSpillover event (content leaving system prompt).

        When the system prompt evicts content due to token budget, the
        corresponding KV cache blocks should be spilled from VRAM to DDR5
        so they remain available for warm-back if the content is later
        promoted again.

        Args:
            source_label: The context source label (e.g. "neuron context").
            evicted_tokens: Number of tokens evicted from the system prompt.
            tenant_slug: Tenant identifier for isolation.
        """
        with self._lock:
            cache = self._tq_gpu_cache
            metadata = self._block_metadata

        if cache is None:
            return

        try:
            block_indices = metadata.get_blocks_by_source(source_label)
            if not block_indices:
                logger.debug(
                    "TierCacheBridge: no blocks for spillover source=%s tenant=%s",
                    source_label, tenant_slug,
                )
                return

            import torch
            idx_tensor = torch.tensor(block_indices, dtype=torch.long)
            cache.spill_blocks(idx_tensor)

            n = len(block_indices)
            bytes_moved = self._estimate_block_bytes(cache, n)
            with self._lock:
                self._total_spills += n
                self._bytes_spilled += bytes_moved

            logger.info(
                "Spilled %d blocks for spillover: source=%s tokens=%d tenant=%s",
                n, source_label, evicted_tokens, tenant_slug,
            )

        except ImportError:
            pass
        except Exception as exc:
            logger.debug(
                "TierCacheBridge: spillover error source=%s: %s",
                source_label, exc,
            )

    # =========================================================================
    # STATISTICS
    # =========================================================================

    def get_bridge_stats(self) -> Dict[str, Any]:
        """Return bridge operation statistics.

        Returns:
            Dict with keys: total_warms, total_spills, total_frees,
            bytes_warmed, bytes_spilled, tracked_keys.
        """
        with self._lock:
            return {
                "total_warms": self._total_warms,
                "total_spills": self._total_spills,
                "total_frees": self._total_frees,
                "bytes_warmed": self._bytes_warmed,
                "bytes_spilled": self._bytes_spilled,
                "tracked_keys": self._block_metadata.count(),
            }

    # =========================================================================
    # THRESHOLD SUGGESTIONS
    # =========================================================================

    @staticmethod
    def suggest_tier_adjustments(cache_stats: Dict[str, Any]) -> Dict[str, Any]:
        """Suggest ContextTierManager threshold adjustments based on DDR5 capacity.

        Given the cold tier stats from TQGPUCache.cold_tier_stats(), returns
        suggested PROMOTE_THRESHOLDS and DEMOTE_THRESHOLDS adjustments.

        Strategy:
          - DDR5 has plenty of room (< 50% full): lower promotion thresholds
            so content gets promoted faster, which means the bridge will warm
            blocks sooner.
          - DDR5 is moderately full (50-80%): keep defaults.
          - DDR5 is nearly full (> 80%): raise demotion thresholds so content
            stays in VRAM longer (fewer spills to an almost-full cold tier).

        Args:
            cache_stats: Dict from TQGPUCache.cold_tier_stats() with keys:
                cold_blocks, max_blocks, cold_mb, cold_tokens.

        Returns:
            Dict with 'PROMOTE_THRESHOLDS' and 'DEMOTE_THRESHOLDS' suggestions,
            plus 'reason' explaining the recommendation.
        """
        cold_blocks = cache_stats.get("cold_blocks", 0)
        max_blocks = cache_stats.get("max_blocks", 1)
        utilization = cold_blocks / max(max_blocks, 1)

        # Default thresholds (from ContextTierManager)
        default_promote = {
            ("tier1", "tier2"): 2,
            ("tier2", "tier3"): 5,
            ("tier3", "tier4"): 10,
        }
        default_demote = {
            "tier1": 1800,
            "tier2": 7200,
            "tier3": 604800,
        }

        if utilization < 0.5:
            # DDR5 has lots of capacity -- promote faster (lower thresholds)
            promote = {
                ("tier1", "tier2"): 1,
                ("tier2", "tier3"): 3,
                ("tier3", "tier4"): 7,
            }
            demote = dict(default_demote)
            reason = (
                f"DDR5 cold tier at {utilization:.0%} capacity "
                f"({cold_blocks}/{max_blocks} blocks). "
                "Lowering promotion thresholds to warm blocks sooner."
            )
        elif utilization > 0.8:
            # DDR5 is nearly full -- raise demotion thresholds (keep in VRAM)
            promote = dict(default_promote)
            demote = {
                "tier1": 3600,     # 1hr instead of 30min
                "tier2": 14400,    # 4hr instead of 2hr
                "tier3": 1209600,  # 14 days instead of 7 days
            }
            reason = (
                f"DDR5 cold tier at {utilization:.0%} capacity "
                f"({cold_blocks}/{max_blocks} blocks). "
                "Raising demotion thresholds to reduce spills to full cold tier."
            )
        else:
            # Moderate utilization -- keep defaults
            promote = dict(default_promote)
            demote = dict(default_demote)
            reason = (
                f"DDR5 cold tier at {utilization:.0%} capacity "
                f"({cold_blocks}/{max_blocks} blocks). "
                "Thresholds are appropriate for current load."
            )

        return {
            "PROMOTE_THRESHOLDS": promote,
            "DEMOTE_THRESHOLDS": demote,
            "utilization": utilization,
            "cold_blocks": cold_blocks,
            "max_blocks": max_blocks,
            "reason": reason,
        }

    # =========================================================================
    # TIER MANAGER INTEGRATION
    # =========================================================================

    def hook_into_tier_manager(self, tier_manager: Any) -> None:
        """Monkey-patch the tier manager's act() method to call on_tier_action().

        After patching, every action executed by the tier manager's act()
        method will also trigger the bridge's on_tier_action() callback.
        The original act() behavior is preserved.

        This is safe to call multiple times -- subsequent calls are no-ops.

        Args:
            tier_manager: A ContextTierManager instance.
        """
        if self._hooked:
            logger.debug("TierCacheBridge: already hooked, skipping")
            return

        original_act = tier_manager.act
        bridge = self

        async def _patched_act(actions: list) -> Dict[str, int]:
            """Wrapped act() that notifies the bridge after each action."""
            results = await original_act(actions)

            # Notify bridge for each action (best-effort, never block act())
            for action in actions:
                try:
                    bridge.on_tier_action(action)
                except Exception as exc:
                    logger.debug(
                        "TierCacheBridge: hook callback error: %s", exc
                    )

            return results

        tier_manager.act = _patched_act
        self._hooked = True
        logger.info("TierCacheBridge hooked into ContextTierManager.act()")

    # =========================================================================
    # GRAPH-INFORMED SPILL SELECTION
    # =========================================================================

    def select_spill_candidates(self, n_blocks: int) -> List[int]:
        """Choose which blocks to spill — graph-informed if available.

        When KVCacheGraph is available, uses graph connectivity and importance
        scoring to select the least-valuable blocks for eviction.  Falls back
        to returning an empty list (caller uses default LRU/FIFO).
        """
        graph = self._get_kv_graph()
        if graph is not None:
            try:
                candidates = graph.suggest_eviction(
                    n_blocks,
                    # Physical VRAM manager: ONE model's cache serves every
                    # tenant, so global ranking is its legitimate job.
                    allow_global=True,
                )
                if candidates:
                    return candidates
            except Exception as exc:
                logger.debug(
                    "Graph-informed spill selection failed: %s", exc
                )
        return []  # Caller falls back to default selection

    def concept_prefetch(
        self, context_concepts: Dict[str, float], max_blocks: int = 16,
    ) -> List[int]:
        """Pre-promote cold-tier blocks whose concepts match incoming context.

        Called when a new user message arrives. Blocks whose concept cell
        activations overlap with the context get warmed from DDR5 -> VRAM
        before the attention computation needs them.

        Returns list of block indices that were warmed.
        """
        graph = self._get_kv_graph()
        if graph is None:
            return []

        try:
            candidates = graph.suggest_prefetch_concept(
                context_concepts, max_suggestions=max_blocks,
                allow_global=True,  # physical VRAM manager
            )
            if not candidates:
                return []

            with self._lock:
                cache = self._tq_gpu_cache
            if cache is None:
                return []

            import torch
            idx_tensor = torch.tensor(candidates, dtype=torch.long)
            cache.warm_blocks(idx_tensor)

            n = len(candidates)
            bytes_moved = self._estimate_block_bytes(cache, n)
            with self._lock:
                self._total_warms += n
                self._bytes_warmed += bytes_moved

            self._emit_graph_warm(candidates)
            logger.debug(
                "Concept-prefetched %d blocks (top concepts: %s)",
                n,
                list(context_concepts.keys())[:3],
            )
            return candidates
        except ImportError:
            return []
        except Exception as exc:
            logger.debug("Concept prefetch failed: %s", exc)
            return []

    # =========================================================================
    # KVCACHE GRAPH INTEGRATION
    # =========================================================================

    @staticmethod
    def _get_kv_graph():
        """Get KVCacheGraph singleton (lazy, optional)."""
        try:
            from aither_kvcache.kvcache_graph import get_kvcache_graph
            return get_kvcache_graph()
        except Exception:
            return None

    def _emit_graph_spill(self, block_indices: List[int]) -> None:
        """Notify KVCacheGraph that blocks were spilled to DDR5."""
        graph = self._get_kv_graph()
        if graph is not None:
            graph.on_spill(block_indices)

    def _emit_graph_warm(self, block_indices: List[int]) -> None:
        """Notify KVCacheGraph that blocks were warmed back to VRAM."""
        graph = self._get_kv_graph()
        if graph is not None:
            graph.on_warm(block_indices)

    # =========================================================================
    # INTERNAL HELPERS
    # =========================================================================

    @staticmethod
    def _estimate_block_bytes(cache: Any, num_blocks: int) -> int:
        """Estimate bytes moved for a given number of blocks.

        Uses the cache geometry to compute the per-block byte size across
        all layers: 2 (K+V) * num_layers * block_size * num_kv_heads *
        (packed_dim + 4 bytes for norms).

        Args:
            cache: TQGPUCache instance.
            num_blocks: Number of blocks being moved.

        Returns:
            Estimated byte count.
        """
        try:
            num_layers = getattr(cache, "num_layers", 0)
            block_size = getattr(cache, "block_size", 0)
            num_kv_heads = getattr(cache, "num_kv_heads", 0)
            packed_dim = getattr(cache, "packed_dim", 0)

            per_block = (
                2 * num_layers * block_size * num_kv_heads * (packed_dim + 4)
            )
            return per_block * num_blocks
        except Exception:
            return 0


# =============================================================================
# SINGLETON
# =============================================================================

_tier_cache_bridge: Optional[TierCacheBridge] = None
_singleton_lock = threading.Lock()


def get_tier_cache_bridge() -> TierCacheBridge:
    """Get the module-level TierCacheBridge singleton.

    Thread-safe. Creates the bridge on first call. The bridge starts in
    unconfigured mode (no TQGPUCache) -- call configure() once GPU
    resources are available.

    Returns:
        The singleton TierCacheBridge instance.
    """
    global _tier_cache_bridge
    if _tier_cache_bridge is None:
        with _singleton_lock:
            if _tier_cache_bridge is None:
                _tier_cache_bridge = TierCacheBridge()
    return _tier_cache_bridge
