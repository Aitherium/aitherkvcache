"""Tests for Wave 2 actions #045, #046, and #049 in aitherkvcache."""

from __future__ import annotations

from pathlib import Path

from aither_kvcache.bench_receipt import (
    build_receipt,
    compare_receipts,
    validate_receipt,
    write_receipt,
)
from aither_kvcache.device import detect_device, resolve_torch_device

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_weight_mirror_workflows_removed() -> None:
    wf_dir = REPO_ROOT / ".github" / "workflows"
    remaining = sorted(p.name for p in wf_dir.glob("*.yml"))
    for forbidden in (
        "build-body-gguf.yml",
        "hash-release-object.yml",
        "mirror-hf-set.yml",
        "mirror-hf-to-release.yml",
        "mirror-release-to-hf.yml",
        "mirror-to-release.yml",
    ):
        assert forbidden not in remaining
    assert "ci.yml" in remaining
    assert "publish.yml" in remaining


def test_device_helper_supports_cpu_and_auto() -> None:
    info = detect_device("cpu")
    assert info.backend == "cpu"
    assert info.torch_device == "cpu"
    auto = detect_device("auto")
    assert auto.backend in ("cuda", "rocm", "mps", "cpu")
    assert resolve_torch_device("cpu") == "cpu"


def test_benchmark_receipt_validation_and_regression_gate(tmp_path: Path) -> None:
    base = build_receipt(
        suite="kvcache-tq2",
        backend="cpu",
        hardware="ci-x86_64",
        commit_sha="deadbeef",
        metrics={"tokens_per_sec": 100.0, "p95_ms": 10.0},
    )
    assert validate_receipt(base.to_dict()) == []
    out = write_receipt(tmp_path / "receipt.json", base)
    assert out.is_file()

    good = build_receipt(
        suite="kvcache-tq2",
        backend="cpu",
        hardware="ci-x86_64",
        commit_sha="feedface",
        metrics={"tokens_per_sec": 99.0, "p95_ms": 10.2},
    )
    assert compare_receipts(base.to_dict(), good.to_dict(), max_regression_pct=5.0) == []

    bad = build_receipt(
        suite="kvcache-tq2",
        backend="cpu",
        hardware="ci-x86_64",
        commit_sha="bad00001",
        metrics={"tokens_per_sec": 80.0, "p95_ms": 14.0},
    )
    regs = compare_receipts(base.to_dict(), bad.to_dict(), max_regression_pct=5.0)
    assert len(regs) == 2
