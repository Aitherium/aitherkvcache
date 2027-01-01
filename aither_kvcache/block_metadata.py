"""
Block-level semantic metadata for the TurboQuant KV cache.

Bridges the gap between opaque block-addressed GPU cache and the
application-level context pipeline.  Two classes:

  BlockMetadataTable — tracks per-block provenance, importance, attention
                       recency, and eviction priority.
  PrefixPinManager  — pins stable prefix blocks (axioms, identity, etc.)
                       in VRAM so they are never spilled to DDR5.

Both expose module-level singletons via get_block_metadata_table() and
get_prefix_pin_manager().
"""

import logging
import threading
import time
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

logger = logging.getLogger("aither.turboquant.block_metadata")


# ---------------------------------------------------------------------------
# Per-block metadata record
# ---------------------------------------------------------------------------

@dataclass
class BlockMeta:
    """Semantic metadata for a single physical KV cache block."""

    source_layer: str
    """Context layer that produced this block (e.g. 'axioms', 'identity',
    'capabilities', 'neurons', 'memories', 'user_turn', 'history')."""

    importance: float
    """Importance score 0-1, derived from _synthesize_for_budget scoring."""

    created_at: float
    """Timestamp (time.time()) when the block was registered."""

    last_attended: float
    """Timestamp updated whenever attention scores touch this block."""

    eviction_priority: int
    """Lower = evict first.  Pinned blocks get 999."""

    token_range: Tuple[int, int]
    """(start, end) token positions covered by this block."""

    tenant_slug: str
    """Tenant that owns this block."""


# ---------------------------------------------------------------------------
# Eviction priority helpers
# ---------------------------------------------------------------------------

# Default priority tiers by source layer (higher = safer).
_SOURCE_PRIORITY: Dict[str, int] = {
    "axioms": 100,
    "identity": 95,
    "rules": 90,
    "capabilities": 85,
    "soul": 80,
    "will": 70,
    "persona": 65,
    "affect": 60,
    "spirit": 55,
    "neurons": 40,
    "memories": 35,
    "history": 20,
    "user_turn": 15,
}
_DEFAULT_PRIORITY = 10


def _priority_for_source(source_layer: str, importance: float) -> int:
    """Compute eviction priority from source layer and importance score.

    Higher value = less likely to be evicted.  The base comes from the
    source tier; importance (0-1) adds up to 9 bonus points within that
    tier so blocks from the same source are still differentiated.
    """
    base = _SOURCE_PRIORITY.get(source_layer, _DEFAULT_PRIORITY)
    bonus = int(importance * 9)
    return base + bonus


# ---------------------------------------------------------------------------
# BlockMetadataTable
# ---------------------------------------------------------------------------

class BlockMetadataTable:
    """Thread-safe mapping from physical block indices to semantic metadata.

    Typical lifecycle::

        table.register_blocks([4, 5, 6], "axioms", importance=1.0,
                              token_range=(0, 384), tenant_slug="core")
        table.update_attention([4, 5], time.time())
        victims = table.get_eviction_candidates(2, protect_sources={"axioms"})
        table.remove_blocks(victims)
    """

    def __init__(self) -> None:
        self._blocks: Dict[int, BlockMeta] = {}
        self._lock = threading.Lock()

    # -- Registration -------------------------------------------------------

    def register_blocks(
        self,
        block_indices: List[int],
        source_layer: str,
        importance: float,
        token_range: Tuple[int, int],
        tenant_slug: str,
    ) -> None:
        """Register newly allocated blocks with their semantic provenance.

        Args:
            block_indices: Physical block indices to register.
            source_layer:  Context layer name (e.g. ``"axioms"``).
            importance:    Float 0-1 from budget scoring.
            token_range:   ``(start, end)`` token positions for the group.
            tenant_slug:   Owning tenant slug.
        """
        importance = max(0.0, min(1.0, importance))
        now = time.time()
        priority = _priority_for_source(source_layer, importance)

        with self._lock:
            for idx in block_indices:
                self._blocks[idx] = BlockMeta(
                    source_layer=source_layer,
                    importance=importance,
                    created_at=now,
                    last_attended=now,
                    eviction_priority=priority,
                    token_range=token_range,
                    tenant_slug=tenant_slug,
                )

        logger.debug(
            "Registered %d blocks for source=%s importance=%.2f tenant=%s",
            len(block_indices), source_layer, importance, tenant_slug,
        )

    # -- Attention tracking -------------------------------------------------

    def update_attention(
        self,
        block_indices: List[int],
        timestamp: Optional[float] = None,
    ) -> None:
        """Update ``last_attended`` after a decode step reads these blocks.

        Args:
            block_indices: Blocks that were attended to.
            timestamp:     Override for testing; defaults to ``time.time()``.
        """
        ts = timestamp if timestamp is not None else time.time()
        with self._lock:
            for idx in block_indices:
                meta = self._blocks.get(idx)
                if meta is not None:
                    meta.last_attended = ts

    # -- Eviction -----------------------------------------------------------

    def get_eviction_candidates(
        self,
        n_blocks: int,
        protect_sources: Optional[Set[str]] = None,
    ) -> List[int]:
        """Return up to *n_blocks* block indices eligible for eviction.

        Blocks are sorted by ``eviction_priority`` ascending (lowest first),
        then by ``last_attended`` ascending (least-recently-attended first).

        Args:
            n_blocks:        Number of blocks to return.
            protect_sources: Source layer names that must never be evicted
                             (e.g. ``{"axioms", "identity"}``).

        Returns:
            List of block indices, length <= *n_blocks*.
        """
        protect = protect_sources or set()

        with self._lock:
            candidates = [
                (idx, meta)
                for idx, meta in self._blocks.items()
                if meta.source_layer not in protect
            ]

        # Sort: lowest priority first, then least-recently-attended first
        candidates.sort(key=lambda pair: (pair[1].eviction_priority,
                                          pair[1].last_attended))
        return [idx for idx, _ in candidates[:n_blocks]]

    # -- Queries ------------------------------------------------------------

    def get_blocks_by_source(self, source_layer: str) -> List[int]:
        """Return all block indices belonging to *source_layer*."""
        with self._lock:
            return [
                idx for idx, meta in self._blocks.items()
                if meta.source_layer == source_layer
            ]

    def get_block_meta(self, block_idx: int) -> Optional[BlockMeta]:
        """Return metadata for a single block, or ``None``."""
        with self._lock:
            return self._blocks.get(block_idx)

    def get_stats(self) -> Dict:
        """Summary statistics for monitoring.

        Returns:
            Dict with ``total_blocks``, ``by_source`` (count per layer),
            ``by_tenant`` (count per tenant), and ``oldest_block_age_s``.
        """
        with self._lock:
            by_source: Dict[str, int] = {}
            by_tenant: Dict[str, int] = {}
            oldest = time.time()

            for meta in self._blocks.values():
                by_source[meta.source_layer] = by_source.get(
                    meta.source_layer, 0) + 1
                by_tenant[meta.tenant_slug] = by_tenant.get(
                    meta.tenant_slug, 0) + 1
                if meta.created_at < oldest:
                    oldest = meta.created_at

            total = len(self._blocks)

        return {
            "total_blocks": total,
            "by_source": by_source,
            "by_tenant": by_tenant,
            "oldest_block_age_s": round(time.time() - oldest, 2) if total else 0.0,
        }

    # -- Cleanup ------------------------------------------------------------

    def remove_blocks(self, block_indices: List[int]) -> None:
        """Remove metadata for freed blocks.

        Args:
            block_indices: Blocks that have been freed/evicted.
        """
        with self._lock:
            for idx in block_indices:
                self._blocks.pop(idx, None)

        logger.debug("Removed metadata for %d blocks", len(block_indices))

    # -- Internal -----------------------------------------------------------

    def _set_eviction_priority(self, block_idx: int, priority: int) -> None:
        """Override eviction priority (used by PrefixPinManager)."""
        with self._lock:
            meta = self._blocks.get(block_idx)
            if meta is not None:
                meta.eviction_priority = priority

    def __len__(self) -> int:
        with self._lock:
            return len(self._blocks)


# ---------------------------------------------------------------------------
# PrefixPinManager
# ---------------------------------------------------------------------------

class PrefixPinManager:
    """Pins stable prefix blocks in VRAM so they are never evicted.

    Only blocks from ``PINNABLE_SOURCES`` can be pinned.  Pinned blocks have
    their ``eviction_priority`` set to 999 in the ``BlockMetadataTable``,
    making them effectively immortal with respect to the eviction policy.

    Typical usage::

        pin_mgr = get_prefix_pin_manager()
        pin_mgr.pin_prefix_blocks([0, 1, 2], "axioms")
        assert pin_mgr.is_pinned(0)
    """

    PINNABLE_SOURCES: FrozenSet[str] = frozenset({
        "axioms", "identity", "rules", "capabilities", "soul",
    })

    PIN_PRIORITY: int = 999

    def __init__(self, metadata_table: Optional[BlockMetadataTable] = None) -> None:
        self._table = metadata_table or get_block_metadata_table()
        self._pinned: Set[int] = set()
        self._lock = threading.Lock()

    # -- Pin / unpin --------------------------------------------------------

    def pin_prefix_blocks(
        self,
        block_indices: List[int],
        source_layer: str,
    ) -> None:
        """Pin blocks in VRAM.

        Args:
            block_indices: Physical block indices to pin.
            source_layer:  Must be one of ``PINNABLE_SOURCES``.

        Raises:
            ValueError: If *source_layer* is not pinnable.
        """
        if source_layer not in self.PINNABLE_SOURCES:
            raise ValueError(
                f"Cannot pin source_layer={source_layer!r}. "
                f"Pinnable sources: {sorted(self.PINNABLE_SOURCES)}"
            )

        with self._lock:
            for idx in block_indices:
                self._pinned.add(idx)
                self._table._set_eviction_priority(idx, self.PIN_PRIORITY)

        logger.info(
            "Pinned %d blocks for source=%s (total pinned: %d)",
            len(block_indices), source_layer, len(self._pinned),
        )

    def unpin_blocks(self, block_indices: List[int]) -> None:
        """Unpin blocks, restoring normal eviction priority.

        The eviction priority is recalculated from the block's stored
        metadata.  Rarely needed — only for dynamic prefix updates.

        Args:
            block_indices: Blocks to unpin.
        """
        with self._lock:
            for idx in block_indices:
                self._pinned.discard(idx)
                meta = self._table.get_block_meta(idx)
                if meta is not None:
                    restored = _priority_for_source(
                        meta.source_layer, meta.importance)
                    self._table._set_eviction_priority(idx, restored)

        logger.info("Unpinned %d blocks", len(block_indices))

    # -- Queries ------------------------------------------------------------

    def is_pinned(self, block_idx: int) -> bool:
        """Check whether a block is pinned."""
        with self._lock:
            return block_idx in self._pinned

    def get_pinned_blocks(self) -> List[int]:
        """Return all pinned block indices (sorted for determinism)."""
        with self._lock:
            return sorted(self._pinned)

    def get_pinned_token_count(self) -> int:
        """Total tokens covered by pinned blocks.

        Reads ``token_range`` from the ``BlockMetadataTable`` and sums
        the span of each pinned block.
        """
        total = 0
        with self._lock:
            for idx in self._pinned:
                meta = self._table.get_block_meta(idx)
                if meta is not None:
                    start, end = meta.token_range
                    total += max(0, end - start)
        return total

    def __len__(self) -> int:
        with self._lock:
            return len(self._pinned)


# ---------------------------------------------------------------------------
# Module-level singletons
# ---------------------------------------------------------------------------

_block_metadata_table: Optional[BlockMetadataTable] = None
_block_metadata_lock = threading.Lock()

_prefix_pin_manager: Optional[PrefixPinManager] = None
_prefix_pin_lock = threading.Lock()


def get_block_metadata_table() -> BlockMetadataTable:
    """Return the process-wide BlockMetadataTable singleton."""
    global _block_metadata_table
    if _block_metadata_table is None:
        with _block_metadata_lock:
            if _block_metadata_table is None:
                _block_metadata_table = BlockMetadataTable()
                logger.info("BlockMetadataTable singleton created")
    return _block_metadata_table


def get_prefix_pin_manager() -> PrefixPinManager:
    """Return the process-wide PrefixPinManager singleton."""
    global _prefix_pin_manager
    if _prefix_pin_manager is None:
        with _prefix_pin_lock:
            if _prefix_pin_manager is None:
                _prefix_pin_manager = PrefixPinManager(get_block_metadata_table())
                logger.info("PrefixPinManager singleton created")
    return _prefix_pin_manager
