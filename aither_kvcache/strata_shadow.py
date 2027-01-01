"""Standalone KV-cache shadow persistence protocol and default local/in-memory store.

Provides a zero-private-dependency implementation of ``StrataCacheShadow`` and
``get_strata_cache_shadow()`` for external ``aither-kvcache`` users. Callers can
supply any custom storage backend implementing ``ShadowStorageBackend`` (put,
get, delete, list_keys) or use the built-in ``MemoryShadowStorage`` / local
directory backend.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Protocol, runtime_checkable

logger = logging.getLogger("aither.kvcache.strata_shadow")


def _is_safe_tenant_slug(tenant_slug: str) -> bool:
    """Validate tenant_slug format — reject path traversal and special chars."""
    if not tenant_slug or not isinstance(tenant_slug, str):
        return False
    return bool(re.match(r"^[a-z0-9][a-z0-9_-]{0,62}$", tenant_slug))


@dataclass
class BlockSnapshot:
    """Serializable metadata for a single KV-cache block."""

    block_idx: int
    source_layer: str
    importance: float
    token_range: list[int]
    tenant_slug: str
    pinned: bool = False


@dataclass
class SessionManifest:
    """Full manifest for a shadowed KV-cache session."""

    session_id: str
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    num_layers: int = 0
    num_blocks: int = 0
    block_size: int = 16
    num_kv_heads: int = 8
    packed_dim: int = 64
    total_tokens: int = 0
    blocks: list[BlockSnapshot] = field(default_factory=list)
    prefix_hash: str = ""
    model_name: str = ""
    tenant_slug: str = "platform"
    expires_at: float = 0.0

    def to_json(self) -> str:
        return json.dumps(asdict(self), separators=(",", ":"))

    @classmethod
    def from_json(cls, data: str) -> SessionManifest:
        raw = json.loads(data)
        blocks = [BlockSnapshot(**b) for b in raw.pop("blocks", [])]
        return cls(blocks=blocks, **raw)

__all__ = [
    "BlockSnapshot",
    "DiskShadowStorage",
    "MemoryShadowStorage",
    "SessionManifest",
    "ShadowStorageBackend",
    "StrataCacheShadow",
    "get_strata_cache_shadow",
]


@runtime_checkable
class ShadowStorageBackend(Protocol):
    """Minimal key-value blob protocol for KV shadow persistence."""

    def put(self, key: str, data: bytes) -> bool: ...

    def get(self, key: str) -> Optional[bytes]: ...

    def delete(self, key: str) -> bool: ...

    def list_keys(self, prefix: str = "") -> List[str]: ...


class MemoryShadowStorage:
    """Thread-safe in-memory shadow backend (default standalone fallback)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._blobs: Dict[str, bytes] = {}

    def put(self, key: str, data: bytes) -> bool:
        with self._lock:
            self._blobs[key] = bytes(data)
        return True

    def get(self, key: str) -> Optional[bytes]:
        with self._lock:
            return self._blobs.get(key)

    def delete(self, key: str) -> bool:
        with self._lock:
            return self._blobs.pop(key, None) is not None

    def list_keys(self, prefix: str = "") -> List[str]:
        with self._lock:
            return sorted(k for k in self._blobs if k.startswith(prefix))


class DiskShadowStorage:
    """Local filesystem shadow backend rooted under a dedicated directory."""

    def __init__(self, root: Path | str) -> None:
        self._root = Path(root).resolve()
        self._root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _resolve(self, key: str) -> Path:
        clean = key.lstrip("/").replace("\\", "/")
        candidate = (self._root / clean).resolve()
        if candidate != self._root and self._root not in candidate.parents:
            raise ValueError(f"Shadow storage key escapes root: {key!r}")
        return candidate

    def put(self, key: str, data: bytes) -> bool:
        path = self._resolve(key)
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return True

    def get(self, key: str) -> Optional[bytes]:
        path = self._resolve(key)
        with self._lock:
            if not path.is_file():
                return None
            return path.read_bytes()

    def delete(self, key: str) -> bool:
        path = self._resolve(key)
        with self._lock:
            if not path.is_file():
                return False
            path.unlink()
            return True

    def list_keys(self, prefix: str = "") -> List[str]:
        out: List[str] = []
        with self._lock:
            for path in self._root.rglob("*"):
                if path.is_file():
                    rel = path.relative_to(self._root).as_posix()
                    if rel.startswith(prefix):
                        out.append(rel)
        return sorted(out)


class StrataCacheShadow:
    """Tenant-scoped KV-cache session shadow manager.

    Stores JSON session manifests and optional serialized block payloads behind
    an injectable :class:`ShadowStorageBackend`. Enforces safe tenant slug
    validation to prevent cross-tenant path traversal.
    """

    def __init__(self, storage: Optional[ShadowStorageBackend] = None) -> None:
        self._storage: ShadowStorageBackend = storage or MemoryShadowStorage()
        self._lock = threading.Lock()
        self._saves = 0
        self._loads = 0

    @staticmethod
    def _manifest_key(tenant_slug: str, session_id: str) -> str:
        if not _is_safe_tenant_slug(tenant_slug):
            raise ValueError(f"Unsafe tenant_slug: {tenant_slug!r}")
        if not session_id or "/" in session_id or "\\" in session_id or ".." in session_id:
            raise ValueError(f"Unsafe session_id: {session_id!r}")
        return f"tenants/{tenant_slug}/sessions/{session_id}/manifest.json"

    def save_manifest(self, manifest: SessionManifest) -> bool:
        """Persist a session manifest under its tenant namespace."""
        manifest.updated_at = time.time()
        key = self._manifest_key(manifest.tenant_slug, manifest.session_id)
        ok = self._storage.put(key, manifest.to_json().encode("utf-8"))
        if ok:
            with self._lock:
                self._saves += 1
        return ok

    def load_manifest(
        self,
        session_id: str,
        *,
        tenant_slug: str = "platform",
    ) -> Optional[SessionManifest]:
        """Load a previously shadowed session manifest if present and unexpired."""
        key = self._manifest_key(tenant_slug, session_id)
        raw = self._storage.get(key)
        if raw is None:
            return None
        manifest = SessionManifest.from_json(raw.decode("utf-8"))
        if manifest.expires_at and time.time() > manifest.expires_at:
            return None
        with self._lock:
            self._loads += 1
        return manifest

    def delete_session(self, session_id: str, *, tenant_slug: str = "platform") -> bool:
        """Delete a shadowed session manifest."""
        key = self._manifest_key(tenant_slug, session_id)
        return self._storage.delete(key)

    def list_sessions(self, *, tenant_slug: str = "platform") -> List[str]:
        """Return all shadowed session IDs for a tenant."""
        if not _is_safe_tenant_slug(tenant_slug):
            raise ValueError(f"Unsafe tenant_slug: {tenant_slug!r}")
        prefix = f"tenants/{tenant_slug}/sessions/"
        sessions: List[str] = []
        for key in self._storage.list_keys(prefix):
            rest = key[len(prefix):]
            if rest.endswith("/manifest.json"):
                sessions.append(rest[: -len("/manifest.json")])
        return sorted(sessions)

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {"saves": self._saves, "loads": self._loads}


_shadow_singleton: Optional[StrataCacheShadow] = None
_shadow_lock = threading.Lock()


def get_strata_cache_shadow(
    storage: Optional[ShadowStorageBackend] = None,
) -> StrataCacheShadow:
    """Return the process-wide standalone ``StrataCacheShadow`` singleton."""
    global _shadow_singleton
    if storage is not None:
        return StrataCacheShadow(storage=storage)
    if _shadow_singleton is None:
        with _shadow_lock:
            if _shadow_singleton is None:
                _shadow_singleton = StrataCacheShadow()
    return _shadow_singleton
