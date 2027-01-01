"""
Request-level tenant registry for per-request KV cache isolation.

Provides a thread-safe mapping of request_id → tenant_slug so that multiple
tenants' requests can be batched in the same vLLM process, with each request's
KV blocks tagged with that request's tenant (not just the instance-level tenant).

Usage:
    # Register a request's tenant at dispatch time
    register_request_tenant(request_id="req-123", tenant_slug="customer-a")

    # Resolve tenant for a block (in block registration)
    tenant = resolve_request_tenant(request_id="req-123", fallback=_instance_tenant())

    # Clean up on request completion
    unregister_request_tenant(request_id="req-123")

Design:
  - Registry is module-level, protected by a threading.Lock
  - Bounded/leak-safe: entries auto-expire after 1 hour (TTL)
  - Resolver precedence: per-request > instance (fallback) > 'platform'
  - Gated by AITHER_REQUEST_TENANT_ISOLATION env flag (default=OFF)

Gate:
  Set AITHER_REQUEST_TENANT_ISOLATION=1 to enable per-request tenant tracking.
  When disabled, behavior is identical to today (instance-level fallback only).
"""

import hashlib
import hmac
import logging
import os
import threading
import time
from typing import Dict, Optional, Tuple

logger = logging.getLogger("aither.turboquant.request_tenant_registry")


# ============================================================================
# Authoritative tenant token (anti-spoofing)
# ============================================================================
# The tenant that rides the OpenAI `user` field MUST NOT be trusted raw: vLLM's
# endpoint may be reachable by a caller that bypasses the gateway, so a plain
# `user=<tenant>` is client-asserted and forgeable. Instead the gateway (which
# holds the shared signing key) HMAC-signs the tenant, and vLLM verifies it.
# An unsigned or wrongly-signed value is REFUSED (fail-closed → falls back to the
# instance tenant), so no caller can claim another tenant by setting `user`.
#
# Key is injected from AitherSecrets into BOTH images as AITHER_TENANT_SIGNING_KEY.
# When no key is configured the feature CANNOT trust any per-request tenant, so
# sign() yields nothing and verify() rejects everything — the safe default.
_TOKEN_SEP = "|"

# Signed tokens expire quickly so a captured `user` value cannot be replayed
# indefinitely for another same-tenant request. The gateway mints a fresh token
# per call; 120s comfortably covers dispatch + queue wait without a long window.
_DEFAULT_TOKEN_TTL_SECONDS = 120

# request_id embedding: the transport that carries the verified tenant across
# vLLM v1's process boundary. The OpenAI serving layer (which sees `user`) runs
# in the API-server process; the block manager (which tags KV blocks) runs in a
# SEPARATE EngineCore process, so a module-level registry populated at the
# serving layer is invisible there. vLLM threads `request_id` verbatim from the
# frontend into EngineCore, so prefixing the tenant onto it is a boundary-safe
# side channel: embed at dispatch, parse in _resolve_request_tenant.
_RID_PREFIX = "tqt1:"
_RID_SEP = "~"

# One-time cache for the AitherSecrets fallback (only consulted when env is
# empty). Env stays authoritative so a rotated key (restart) is honoured and
# tests that set the env var take effect immediately.
_secrets_key_cache: Optional[bytes] = None
_secrets_key_tried = False


def _signing_key() -> bytes:
    """Resolve the tenant signing key from ``AITHER_TENANT_SIGNING_KEY``.

    Returns ``b""`` when unset (fail-closed: signing returns None and
    verification rejects all tokens).
    """
    raw = os.environ.get("AITHER_TENANT_SIGNING_KEY", "")
    return raw.encode("utf-8") if raw else b""


def sign_tenant_token(
    tenant_slug: str,
    *,
    now: Optional[float] = None,
    ttl_seconds: int = _DEFAULT_TOKEN_TTL_SECONDS,
) -> Optional[str]:
    """Produce a gateway-authoritative `<tenant>|<exp>|<hmac>` token, or None.

    The expiry is bound INTO the signature so it cannot be extended by an
    attacker. None when there is nothing to sign or no signing key is
    configured — the caller must then omit the `user` field so vLLM falls back
    to the instance tenant. `now` is injectable for deterministic tests.
    """
    key = _signing_key()
    # Reject BOTH separators: `|` would break token parsing, `~` would let a
    # tenant slug smuggle a request_id boundary into the embedded id. Refusing
    # here (in addition to embed_tenant_in_request_id) keeps the guard symmetric.
    if (not tenant_slug or _TOKEN_SEP in tenant_slug
            or _RID_SEP in tenant_slug or not key):
        return None
    exp = int((now if now is not None else time.time()) + ttl_seconds)
    payload = f"{tenant_slug}{_TOKEN_SEP}{exp}"
    sig = hmac.new(key, payload.encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{payload}{_TOKEN_SEP}{sig}"


def verify_tenant_token(
    token: Optional[str], *, now: Optional[float] = None
) -> Optional[str]:
    """Return the tenant slug iff `token` has a valid, unexpired signature.

    Fail-closed: malformed token, wrong/absent signature, expired token, or an
    unconfigured key all return None so a spoofed/raw/replayed `user` value is
    never honoured.
    """
    key = _signing_key()
    if not token or not key:
        return None
    parts = token.split(_TOKEN_SEP)
    if len(parts) != 3:
        return None
    tenant, exp_str, sig = parts
    if not tenant or not exp_str or not sig:
        return None
    try:
        exp = int(exp_str)
    except (TypeError, ValueError):
        return None
    expected = hmac.new(
        key, f"{tenant}{_TOKEN_SEP}{exp}".encode("utf-8"), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(sig, expected):
        logger.warning("Rejected tenant token with invalid signature")
        return None
    if exp < (now if now is not None else time.time()):
        logger.warning("Rejected expired tenant token")
        return None
    return tenant


def embed_tenant_in_request_id(request_id: str, tenant_slug: str) -> str:
    """Prefix a *verified* tenant onto a vLLM request_id for cross-process transport.

    vLLM v1 runs the OpenAI serving layer and the block manager in separate
    processes; the request_id is one of the few values threaded verbatim between
    them, so this is how the block manager learns the per-request tenant. Returns
    the request_id unchanged when inputs are unusable or already embedded (so it
    is idempotent and never corrupts a non-request-id value).
    """
    if not request_id or not tenant_slug:
        return request_id
    rid = str(request_id)
    if _RID_SEP in tenant_slug or rid.startswith(_RID_PREFIX):
        return request_id
    return f"{_RID_PREFIX}{tenant_slug}{_RID_SEP}{rid}"


def extract_tenant_from_request_id(request_id: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    """Inverse of embed_tenant_in_request_id → (tenant_or_None, original_request_id)."""
    if not request_id:
        return None, request_id
    rid = str(request_id)
    if not rid.startswith(_RID_PREFIX):
        return None, request_id
    tenant, sep, original = rid[len(_RID_PREFIX):].partition(_RID_SEP)
    if not sep or not tenant:
        return None, request_id
    return tenant, original

# ============================================================================
# Feature flag
# ============================================================================

_ENABLED = os.environ.get("AITHER_REQUEST_TENANT_ISOLATION", "0") == "1"

def _warn_if_enabled_without_key() -> bool:
    """Fail loud, not silent: with the flag on but no signing key resolvable,
    every `user` token is rejected and per-request tenants collapse to the
    instance tenant. That is the safe default, but operators must know the
    feature is inert rather than assume it is enforcing. Returns True if a
    warning condition was detected (used by tests)."""
    if _ENABLED and not _signing_key():
        logger.warning(
            "Request-level tenant isolation ENABLED but no AITHER_TENANT_SIGNING_KEY "
            "resolvable (env or AitherSecrets) — per-request tenants will NOT be "
            "honoured; falling back to the instance tenant. Inject the key into "
            "both the gateway and vLLM images to activate enforcement."
        )
        return True
    return False


if _ENABLED:
    logger.info("Request-level tenant isolation ENABLED "
                "(AITHER_REQUEST_TENANT_ISOLATION=1)")
    _warn_if_enabled_without_key()
else:
    logger.debug("Request-level tenant isolation DISABLED "
                 "(set AITHER_REQUEST_TENANT_ISOLATION=1 to enable)")


# ============================================================================
# Thread-safe registry
# ============================================================================

# Module-level state
_lock = threading.Lock()
_registry: Dict[str, Tuple[str, float]] = {}  # request_id -> (tenant_slug, expiry_time)

# TTL for entries (1 hour, should cover most requests)
_DEFAULT_TTL_SECONDS = 3600


def _is_enabled() -> bool:
    """Check if per-request tenant isolation is enabled."""
    return _ENABLED


def set_enabled(enabled: bool) -> None:
    """Override the feature flag at runtime (for testing)."""
    global _ENABLED
    _ENABLED = enabled


def register_request_tenant(request_id: str, tenant_slug: str,
                             ttl_seconds: float = _DEFAULT_TTL_SECONDS) -> None:
    """Register a request's tenant for the lifetime of the request.

    Args:
        request_id: Unique request identifier (from vLLM RequestOutput.request_id
                   or similar).
        tenant_slug: Tenant identifier (e.g., "customer-a", "platform").
        ttl_seconds: Time-to-live in seconds (default 3600 = 1 hour). Entry
                     expires automatically after this duration.

    Returns:
        None. Registry is idempotent; re-registering the same request_id
        updates the TTL.

    Thread-safe.
    """
    if not _ENABLED:
        return

    if not request_id or not tenant_slug:
        logger.debug("Ignoring register_request_tenant: empty request_id or tenant_slug")
        return

    expiry_time = time.time() + ttl_seconds

    with _lock:
        _registry[request_id] = (tenant_slug, expiry_time)

    logger.debug(
        "Registered request %s -> tenant %s (expires in %.0fs)",
        request_id, tenant_slug, ttl_seconds,
    )


def unregister_request_tenant(request_id: str) -> None:
    """Unregister a request's tenant (usually on request completion).

    Args:
        request_id: Unique request identifier.

    Returns:
        None. Safe to call multiple times; no-op if request_id not found.

    Thread-safe.
    """
    if not _ENABLED:
        return

    with _lock:
        if request_id in _registry:
            del _registry[request_id]
            logger.debug("Unregistered request %s", request_id)


def resolve_request_tenant(request_id: Optional[str],
                           instance_tenant: str = "platform",
                           fallback: str = "platform") -> str:
    """Resolve the tenant for a request, with precedence.

    Precedence:
      1. Per-request tenant (if registered and not expired)
      2. Instance tenant (fallback parameter)
      3. 'platform' (final fallback)

    Args:
        request_id: Unique request identifier (can be None).
        instance_tenant: Instance-level tenant (from AITHER_TQ_INSTANCE_TENANT).
                        Used if per-request lookup misses.
        fallback: Final fallback if both per-request and instance miss
                 (default 'platform').

    Returns:
        Resolved tenant_slug string.

    Thread-safe.
    """
    if not _ENABLED or not request_id:
        # When disabled or no request_id, use instance tenant
        return instance_tenant or fallback

    # Primary: tenant embedded in the request_id. This is the only path that
    # survives vLLM v1's frontend→EngineCore process split, so it is checked
    # before the (same-process only) registry.
    embedded, _original = extract_tenant_from_request_id(request_id)
    if embedded:
        return embedded

    now = time.time()
    with _lock:
        if request_id in _registry:
            tenant_slug, expiry_time = _registry[request_id]
            if expiry_time > now:
                # Entry is valid
                return tenant_slug
            else:
                # Entry has expired; clean it up and fall through
                del _registry[request_id]
                logger.debug("Request %s tenant entry expired", request_id)

    # Per-request lookup missed; use instance tenant
    return instance_tenant or fallback


def cleanup_expired_entries(max_age_seconds: float = _DEFAULT_TTL_SECONDS) -> int:
    """Remove expired entries from the registry.

    Periodically called (e.g., by a background task) to prevent unbounded
    growth if requests are never explicitly unregistered.

    Args:
        max_age_seconds: Remove entries older than this (default = TTL).

    Returns:
        Number of entries cleaned up.

    Thread-safe.
    """
    if not _ENABLED:
        return 0

    now = time.time()
    removed = 0

    with _lock:
        expired = [req_id for req_id, (_, expiry) in _registry.items()
                   if expiry <= now]
        for req_id in expired:
            del _registry[req_id]
            removed += 1

    if removed > 0:
        logger.debug("Cleaned up %d expired registry entries", removed)

    return removed


def get_registry_size() -> int:
    """Return the current size of the registry (for monitoring/testing)."""
    with _lock:
        return len(_registry)


def get_registry_snapshot() -> Dict[str, str]:
    """Return a snapshot of the current registry (request_id -> tenant_slug).

    Expired entries are included. Used for testing and debugging.

    Thread-safe.
    """
    with _lock:
        return {
            req_id: tenant_slug
            for req_id, (tenant_slug, expiry) in _registry.items()
        }


def clear_registry() -> None:
    """Clear all entries from the registry (for testing)."""
    with _lock:
        _registry.clear()
