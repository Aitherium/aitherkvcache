"""Schema-validated benchmark receipt emitter and regression gate (Action #049)."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

BENCH_RECEIPT_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class BenchReceipt:
    schema_version: int
    suite: str
    backend: str
    hardware: str
    commit_sha: str
    metrics: dict[str, float]
    timestamp_utc: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_receipt(
    *,
    suite: str,
    backend: str,
    hardware: str,
    commit_sha: str,
    metrics: dict[str, float],
    timestamp_utc: str | None = None,
) -> BenchReceipt:
    if not suite or not backend or not metrics:
        raise ValueError("suite, backend, and non-empty metrics are required")
    clean_metrics = {str(k): float(v) for k, v in metrics.items()}
    return BenchReceipt(
        schema_version=BENCH_RECEIPT_SCHEMA_VERSION,
        suite=suite,
        backend=backend,
        hardware=hardware or "unknown",
        commit_sha=commit_sha or "unknown",
        metrics=clean_metrics,
        timestamp_utc=timestamp_utc or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )


def validate_receipt(payload: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    if payload.get("schema_version") != BENCH_RECEIPT_SCHEMA_VERSION:
        errors.append(f"invalid schema_version: {payload.get('schema_version')!r}")
    for field in ("suite", "backend", "hardware", "commit_sha", "timestamp_utc"):
        if not isinstance(payload.get(field), str) or not str(payload.get(field)).strip():
            errors.append(f"missing or empty field {field!r}")
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        errors.append("metrics must be a non-empty object")
    else:
        for k, v in metrics.items():
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                errors.append(f"metric {k!r} must be numeric")
    return errors


def compare_receipts(
    baseline: dict[str, Any],
    current: dict[str, Any],
    *,
    higher_is_better: set[str] | None = None,
    max_regression_pct: float = 5.0,
) -> list[str]:
    """Compare current metrics against baseline and fail on > max_regression_pct regression."""
    hib = higher_is_better or {"tokens_per_sec", "hit_rate", "compression_ratio"}
    b_metrics = baseline.get("metrics") or {}
    c_metrics = current.get("metrics") or {}
    regressions: list[str] = []
    for key, b_val in b_metrics.items():
        if key not in c_metrics or b_val == 0:
            continue
        c_val = float(c_metrics[key])
        b_f = float(b_val)
        if key in hib:
            delta_pct = ((b_f - c_val) / abs(b_f)) * 100.0
        else:
            delta_pct = ((c_val - b_f) / abs(b_f)) * 100.0
        if delta_pct > max_regression_pct:
            regressions.append(
                f"regression on {key}: baseline={b_f:.4f} current={c_val:.4f} "
                f"(+{delta_pct:.2f}% worse > {max_regression_pct:.2f}%)"
            )
    return regressions


def write_receipt(path: Path, receipt: BenchReceipt) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(receipt.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
