"""Unit tests covering aither_kvcache.kvtransfer modules (rope, geometry, align, mapper, pack, fit, transfer)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from aither_kvcache.kvtransfer import (
    AcceptanceMetrics,
    GramStats,
    KVGeometry,
    PackRefusedError,
    RopeSpec,
    apply_layer_map,
    apply_rope,
    check_pair,
    fit_layer_map,
    load_pack,
    r2_from_gram,
    record_acceptance,
    rotate_to_target,
    strip_rope,
    write_pack,
)
from aither_kvcache.kvtransfer.align import (
    AlignmentSpec,
    build_span_csr,
    causal_violations,
    fractional_spans,
    source_window,
)
from aither_kvcache.kvtransfer.capture import CaptureManifest
from aither_kvcache.kvtransfer.fit import fit_pack
from aither_kvcache.kvtransfer.transfer import translate_cache, translate_span


def _geom(
    model_id: str,
    *,
    family: str = "qwen3",
    n_layers: int = 2,
    n_kv_heads: int = 2,
    head_dim: int = 8,
    rope_theta: float = 10000.0,
    tokenizer_sha256: str = "a" * 64,
) -> KVGeometry:
    return KVGeometry(
        model_id=model_id,
        family=family,
        n_layers=n_layers,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        hidden_size=n_kv_heads * head_dim * 2,
        rope_theta=rope_theta,
        rope_type="default",
        rope_scaling_factor=1.0,
        tokenizer_sha256=tokenizer_sha256,
        torch_dtype="float16",
    )


def test_rope_roundtrip_and_linear_scaling():
    rng = np.random.default_rng(7)
    spec = RopeSpec(head_dim=8, theta=10000.0, rope_type="default")
    positions = np.arange(5, dtype=np.int64)
    keys = rng.standard_normal((2, 5, 8)).astype(np.float32)

    rotated = apply_rope(keys, spec, positions)
    recovered = strip_rope(rotated, spec, positions)
    assert np.allclose(keys, recovered, atol=1e-5)

    target_spec = RopeSpec(head_dim=8, theta=1000000.0, rope_type="linear", scaling_factor=2.0)
    rerotated = rotate_to_target(recovered, target_spec, positions)
    assert np.allclose(strip_rope(rerotated, target_spec, positions), keys, atol=1e-5)

    with pytest.raises(ValueError):
        RopeSpec(head_dim=7, theta=10000.0)


def test_geometry_pair_checks():
    src = _geom("src-model", n_layers=3, n_kv_heads=2, head_dim=8, tokenizer_sha256="1" * 64)
    tgt = _geom("tgt-model", n_layers=2, n_kv_heads=2, head_dim=8, tokenizer_sha256="1" * 64)

    ok_verdict = check_pair(src, tgt, align="positional")
    assert ok_verdict.ok

    self_verdict = check_pair(src, src, align="positional")
    assert not self_verdict.ok
    assert self_verdict.blocking

    diff_tok = _geom("tgt-other", tokenizer_sha256="2" * 64)
    blocked = check_pair(src, diff_tok, align="positional")
    assert not blocked.ok

    span_ok = check_pair(src, diff_tok, align="span")
    assert span_ok.ok
    assert any("span" in flag for flag in span_ok.regime_flags)


def test_span_alignment_csr_is_causal_and_exact_on_identity():
    offsets = [(0, 3), (3, 7), (7, 10)]
    f_start, f_end, _ = fractional_spans(offsets)
    assert len(f_start) == 3 and f_end[-1] == 10.0

    csr = build_span_csr(offsets, offsets, causal=True)
    assert csr.is_identity()
    assert causal_violations(csr, offsets, offsets) == []

    # Different segmentation: target merges two source tokens causally
    src_off = [(0, 2), (2, 4), (4, 8)]
    tgt_off = [(0, 4), (4, 8)]
    csr_merge = build_span_csr(src_off, tgt_off, causal=True)
    assert causal_violations(csr_merge, src_off, tgt_off) == []
    x = np.array([[2.0, 4.0], [6.0, 8.0], [10.0, 12.0]], dtype=np.float32)
    y = csr_merge.apply(x)
    assert np.allclose(y[0], [4.0, 6.0])
    assert np.allclose(y[1], [10.0, 12.0])
    assert source_window(src_off, tgt_off, 0, 2) == (0, 3)


def test_mapper_fit_and_pack_fail_closed_invariants(tmp_path: Path):
    rng = np.random.default_rng(42)
    src = _geom("src-small", n_layers=2, n_kv_heads=2, head_dim=4, tokenizer_sha256="a" * 64)
    tgt = _geom("tgt-small", n_layers=1, n_kv_heads=2, head_dim=4, tokenizer_sha256="a" * 64)

    n_train, n_val = 80, 40
    in_dim = src.n_layers * src.role_width("k")
    out_dim = tgt.role_width("k")
    true_w = rng.standard_normal((in_dim, out_dim)).astype(np.float32)
    true_b = rng.standard_normal((out_dim,)).astype(np.float32)

    x_tr = rng.standard_normal((n_train, in_dim)).astype(np.float32)
    y_tr = x_tr @ true_w + true_b
    x_va = rng.standard_normal((n_val, in_dim)).astype(np.float32)
    y_va = x_va @ true_w + true_b

    g_tr = GramStats.accumulate(x_tr, y_tr)
    g_va = GramStats.accumulate(x_va, y_va)

    lm_k = fit_layer_map(
        g_tr,
        g_va,
        target_layer=0,
        role="k",
        n_source_layers=src.n_layers,
        source_block=src.role_width("k"),
        top_k=src.n_layers,
        n_target_heads=tgt.n_kv_heads,
        head_dim=tgt.head_dim,
    )
    assert lm_k.val_r2_mean > 0.99
    pred = apply_layer_map(x_va, lm_k, src.role_width("k"))
    assert np.allclose(pred, y_va, atol=1e-2)
    assert np.all(r2_from_gram(g_va, lm_k.weight, lm_k.bias) > 0.99)

    lm_v = fit_layer_map(
        g_tr,
        g_va,
        target_layer=0,
        role="v",
        n_source_layers=src.n_layers,
        source_block=src.role_width("v"),
        top_k=src.n_layers,
        n_target_heads=tgt.n_kv_heads,
        head_dim=tgt.head_dim,
    )

    pack_dir = tmp_path / "pack"
    write_pack(
        pack_dir,
        {"k": [lm_k], "v": [lm_v]},
        source=src,
        target=tgt,
        top_k=src.n_layers,
        regime_flags=[],
        train_tokens=n_train,
        val_tokens=n_val,
        corpus_sha256="c" * 64,
        created_at=0.0,
    )

    # KVT003: Unaccepted pack must fail closed when require_acceptance=True
    with pytest.raises(PackRefusedError, match="KVT003"):
        load_pack(pack_dir, live_source=src, live_target=tgt, require_acceptance=True)

    # KVT007: Too few acceptance positions fails closed
    record_acceptance(
        pack_dir,
        AcceptanceMetrics(
            top1_agreement=0.95,
            nll_translated=1.05,
            nll_reference=1.00,
            nll_delta=0.05,
            n_positions=10,
            eval_sequences=2,
        ),
    )
    with pytest.raises(PackRefusedError, match="KVT007"):
        load_pack(pack_dir, live_source=src, live_target=tgt)

    # Valid acceptance loads cleanly and translates cache
    record_acceptance(
        pack_dir,
        AcceptanceMetrics(
            top1_agreement=0.92,
            nll_translated=1.08,
            nll_reference=1.00,
            nll_delta=0.08,
            n_positions=512,
            eval_sequences=8,
        ),
    )
    loaded = load_pack(pack_dir, live_source=src, live_target=tgt)
    pos = np.arange(5, dtype=np.int64)
    translated = translate_cache(x_va[:5], x_va[:5], loaded, pos)
    assert len(translated) == tgt.n_layers
    assert translated[0][0].shape == (1, tgt.n_kv_heads, 5, tgt.head_dim)

    # KVT006: Weight file tampering must fail closed
    weights_path = pack_dir / "mapper.npz"
    weights_path.write_bytes(weights_path.read_bytes() + b"tamper")
    with pytest.raises(PackRefusedError, match="KVT006"):
        load_pack(pack_dir, live_source=src, live_target=tgt)


def test_fit_pack_and_span_translate_end_to_end(tmp_path: Path):
    rng = np.random.default_rng(123)
    src = _geom("src-span", n_layers=1, n_kv_heads=2, head_dim=4, tokenizer_sha256="1" * 64)
    tgt = _geom("tgt-span", n_layers=1, n_kv_heads=2, head_dim=4, tokenizer_sha256="2" * 64)
    align = AlignmentSpec.span(
        source_tokenizer_sha256=src.tokenizer_sha256,
        target_tokenizer_sha256=tgt.tokenizer_sha256,
    )

    cap_dir = tmp_path / "capture"
    cap_dir.mkdir()
    src_w = src.n_layers * src.role_width("k")
    tgt_w = tgt.role_width("k")
    tr_n, va_n = 48, 24

    for split, n in (("train", tr_n), ("val", va_n)):
        x = rng.standard_normal((n, src_w)).astype(np.float32)
        np.save(cap_dir / f"{split}_src_k.npy", x)
        np.save(cap_dir / f"{split}_src_v.npy", x)
        np.save(cap_dir / f"{split}_tgt_k.npy", x[:, :tgt_w] * 0.5 + 0.1)
        np.save(cap_dir / f"{split}_tgt_v.npy", x[:, :tgt_w] * 0.25 - 0.1)

    CaptureManifest(
        source=src.to_dict(),
        target=tgt.to_dict(),
        seq_len=tr_n,
        n_train_tokens=tr_n,
        n_val_tokens=va_n,
        n_train_docs=1,
        n_val_docs=1,
        corpus_sha256="e" * 64,
        regime_flags=[],
        created_at=0.0,
        alignment={"spec": align.to_dict(), "digest": align.digest()},
    ).write(cap_dir)

    out_dir = tmp_path / "fitted_pack"
    summary = fit_pack(cap_dir, out_dir, top_k=1)
    assert "k" in summary and "v" in summary

    # Record valid acceptance and verify translate_span works end-to-end
    record_acceptance(
        out_dir,
        AcceptanceMetrics(
            top1_agreement=0.90,
            nll_translated=1.10,
            nll_reference=1.00,
            nll_delta=0.10,
            n_positions=512,
            eval_sequences=8,
        ),
    )
    loaded = load_pack(out_dir, live_source=src, live_target=tgt, live_alignment=align)
    src_off = [(0, 2), (2, 4), (4, 6), (6, 8)]
    tgt_off = [(0, 4), (4, 8)]
    src_flat = rng.standard_normal((len(src_off), src_w)).astype(np.float32)
    pos = np.arange(len(tgt_off), dtype=np.int64)
    out_layers = translate_span(
        src_flat,
        src_flat,
        loaded,
        src_offsets=src_off,
        tgt_offsets=tgt_off,
        positions=pos,
    )
    assert len(out_layers) == 1
    assert out_layers[0][0].shape == (1, tgt.n_kv_heads, len(tgt_off), tgt.head_dim)

    # KVT008: Tampered alignment digest fails closed
    m_path = out_dir / "mapper.manifest.json"
    raw = json.loads(m_path.read_text(encoding="utf-8"))
    raw["alignment"]["digest"] = "0" * 64
    m_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(PackRefusedError, match="KVT008"):
        load_pack(out_dir, live_source=src, live_target=tgt, live_alignment=align)
