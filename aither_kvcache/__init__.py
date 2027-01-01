"""
aither-kvcache — Near-optimal KV cache compression for LLM inference.

Two compression engines:
  TurboQuant    — Vector quantization (Zandieh et al., arXiv:2504.19874)
                  Random rotation → Lloyd-Max scalar quantization → bit packing.
                  2/3/4-bit, 3.8-7.1× compression vs FP16.

  TriAttention  — Spectral KV compression via trigonometric series (NEW in v2.0)
                  Top-F RoPE frequency pairs → 4/8/16-bit coefficient quantization.
                  ~10× compression with bounded approximation error.

Hybrid variant:
  HybridTurboQuant — split-group (tq35/tq25), variance-based + QJL residual

Graph-aware KV cache management:
  KVCacheGraph          — relationship graph over KV cache blocks
  GraphEvictionAdvisor  — background thread for zero-latency eviction decisions

Usage:
    from aither_kvcache import TurboQuant, HybridTurboQuant

    # TurboQuant: 4-bit vector quantization (3.8× compression)
    tq = TurboQuant(head_dim=128, bits=4, device='cuda')
    packed, norms = tq.encode(kv_vectors)
    decoded = tq.decode(packed, norms)

    # TriAttention: spectral compression (~10× compression)
    from aither_kvcache.triattention import TriAttention, TriAttentionConfig
    config = TriAttentionConfig(head_dim=128, num_freqs=12, coeff_bits=4)
    tri = TriAttention(config)
    k_enc, v_enc = tri.encode_kv(keys, values)
    output = tri.decode_step(query, k_enc, v_enc, query_pos, key_positions)

    # Graph-aware eviction
    from aither_kvcache import KVCacheGraph, GraphEvictionAdvisor
    graph = KVCacheGraph(protected_sources={"system"})
    advisor = GraphEvictionAdvisor(graph)
    advisor.start()
    candidates = advisor.get_eviction_candidates(n=16)
"""

from .eviction_advisor import (
    GraphEvictionAdvisor,
    get_graph_eviction_advisor,
    reorder_by_ranking,
)
from .kvcache_graph import (
    EdgeType,
    KVBlockNode,
    KVCacheGraph,
    KVEdge,
    get_kvcache_graph,
)

_LAZY_EXPORTS = {
    "TurboQuant": ("turboquant", "TurboQuant"),
    "TurboQuantConfig": ("turboquant", "TurboQuantConfig"),
    "HybridTurboQuant": (".hybrid_quantizer", "HybridTurboQuant"),
    "HybridLayout": (".hybrid_quantizer", "HybridLayout"),
    "GroupLayout": (".hybrid_quantizer", "GroupLayout"),
}


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        import importlib

        mod_name, attr_name = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name, __name__ if mod_name.startswith(".") else None)
        value = getattr(mod, attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "EdgeType",
    "GraphEvictionAdvisor",
    "GroupLayout",
    "HybridLayout",
    "HybridTurboQuant",
    "KVBlockNode",
    "KVCacheGraph",
    "KVEdge",
    "TurboQuant",
    "TurboQuantConfig",
    "get_graph_eviction_advisor",
    "get_kvcache_graph",
    "reorder_by_ranking",
]
try:
    # The installed distribution's version, so this can never again disagree with
    # pyproject.toml (2.4.1 shipped reporting "2.1.0").
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as _dist_version

    __version__ = _dist_version("aither-kvcache")
except PackageNotFoundError:  # running from a source checkout, not installed
    __version__ = "0+unknown"
