"""Standalone package integrity and export-resolution tests for aither-kvcache (#042).

Ensures that every symbol exported by ``turboquant.__all__`` and
``aither_kvcache.__all__`` resolves without phantom or private ``lib.*``
imports, and exercises the standalone ``block_metadata``,
``request_tenant_registry``, ``tier_cache_bridge``, and ``strata_shadow``
modules directly.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_no_private_or_phantom_imports_in_package_ast():
    """No shipped module may import private AitherOS `lib.*` or nonexistent submodules."""
    forbidden_prefixes = (
        "lib.",
        "aither_kvcache.quantizer",
        "aither_kvcache.packing",
    )
    bad: list[str] = []
    for pkg_dir in (REPO_ROOT / "aither_kvcache", REPO_ROOT / "turboquant"):
        for py_file in sorted(pkg_dir.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            rel = py_file.relative_to(REPO_ROOT).as_posix()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith(forbidden_prefixes):
                            bad.append(f"{rel}:{node.lineno} import {alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module.startswith(forbidden_prefixes):
                        bad.append(f"{rel}:{node.lineno} from {node.module}")
    assert bad == [], f"Forbidden/phantom imports found: {bad}"


def test_turboquant_all_non_torch_exports_resolve_cleanly():
    import turboquant

    torch_only = {"TurboQuant", "TurboQuantConfig"}
    for name in turboquant.__all__:
        if name in torch_only:
            continue
        obj = getattr(turboquant, name)
        assert callable(obj), f"turboquant.{name} should be callable"

    # Invoke every zero-arg factory to guarantee zero deferred ModuleNotFoundError
    assert turboquant.get_block_metadata_table() is not None
    assert turboquant.get_prefix_pin_manager() is not None
    assert turboquant.get_tier_cache_bridge() is not None
    assert turboquant.get_strata_cache_shadow() is not None
    assert turboquant.get_graph_eviction_advisor() is not None
    status = turboquant.get_gb10_fp8_status()
    assert isinstance(status, dict)


def test_standalone_block_metadata_and_prefix_pinning():
    from aither_kvcache.block_metadata import BlockMetadataTable, PrefixPinManager

    table = BlockMetadataTable()
    table.register_blocks([1, 2], source_layer="axioms", importance=0.95, token_range=(0, 32), tenant_slug="acme")
    table.register_blocks([3], source_layer="history", importance=0.2, token_range=(32, 48), tenant_slug="acme")
    assert table.get_block_meta(1).source_layer == "axioms"
    assert table.get_block_meta(3).source_layer == "history"

    mgr = PrefixPinManager(table)
    mgr.pin_prefix_blocks([1, 2], source_layer="axioms")
    assert mgr.is_pinned(1) is True
    assert mgr.is_pinned(3) is False


def test_standalone_request_tenant_registry_sign_verify_and_embed(monkeypatch):
    from aither_kvcache import request_tenant_registry as rtr

    # Fail-closed when key unset
    monkeypatch.delenv("AITHER_TENANT_SIGNING_KEY", raising=False)
    assert rtr.sign_tenant_token("acme") is None
    assert rtr.verify_tenant_token("acme|9999999999|deadbeef") is None

    # Valid round-trip when key set
    monkeypatch.setenv("AITHER_TENANT_SIGNING_KEY", "unit-test-signing-key-2027")
    monkeypatch.setattr(rtr, "_ENABLED", True)
    tok = rtr.sign_tenant_token("acme", now=1_000.0, ttl_seconds=60)
    assert tok is not None
    assert rtr.verify_tenant_token(tok, now=1_010.0) == "acme"
    assert rtr.verify_tenant_token(tok, now=1_100.0) is None

    embedded = rtr.embed_tenant_in_request_id("req-42", "acme")
    assert rtr.extract_tenant_from_request_id(embedded) == ("acme", "req-42")

    rtr.register_request_tenant("req-99", "globex")
    assert rtr.resolve_request_tenant("req-99", fallback="platform") == "globex"
    rtr.unregister_request_tenant("req-99")
    assert rtr.resolve_request_tenant("req-99", fallback="platform") == "platform"


def test_standalone_strata_shadow_memory_and_disk(tmp_path: Path):
    from aither_kvcache.strata_shadow import (
        BlockSnapshot,
        DiskShadowStorage,
        SessionManifest,
        StrataCacheShadow,
    )

    shadow = StrataCacheShadow(storage=DiskShadowStorage(tmp_path / "shadow"))
    manifest = SessionManifest(
        session_id="sess-001",
        tenant_slug="acme",
        num_layers=4,
        num_blocks=2,
        blocks=[
            BlockSnapshot(
                block_idx=0,
                source_layer="system",
                importance=1.0,
                token_range=[0, 16],
                tenant_slug="acme",
                pinned=True,
            )
        ],
    )
    assert shadow.save_manifest(manifest) is True
    loaded = shadow.load_manifest("sess-001", tenant_slug="acme")
    assert loaded is not None
    assert loaded.session_id == "sess-001"
    assert loaded.tenant_slug == "acme"
    assert shadow.list_sessions(tenant_slug="acme") == ["sess-001"]
    assert shadow.load_manifest("sess-001", tenant_slug="other") is None

    # Reject path traversal
    with pytest.raises(ValueError):
        shadow.load_manifest("../escape", tenant_slug="acme")
    with pytest.raises(ValueError):
        shadow.load_manifest("sess-001", tenant_slug="../bad")
