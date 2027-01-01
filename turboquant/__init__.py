"""
TurboQuant — Near-optimal KV cache quantization.

Implements the TurboQuant algorithm from Zandieh et al. (arXiv:2504.19874):
random rotation -> optimal scalar quantization -> bit packing.

Achieves 3.5-bit KV cache compression with zero accuracy loss,
within 2.7x of the information-theoretic optimum.

Usage:
    from turboquant import TurboQuant

    tq = TurboQuant(head_dim=128, bits=4, device='cuda')
    packed, norms = tq.encode(kv_vectors)
    decoded = tq.decode(packed, norms)

    # Validate correctness
    print(tq.validate())

    # Memory savings report
    print(tq.memory_report(seq_len=40000, num_layers=32, num_kv_heads=8))
"""

# TurboQuant / TurboQuantConfig are resolved LAZILY via PEP 562 __getattr__
# so importing metadata/bridge/governance helpers never forces a torch import.
_LAZY_QUANTIZER_NAMES = ("TurboQuant", "TurboQuantConfig")


def __getattr__(name):
    if name in _LAZY_QUANTIZER_NAMES:
        from . import quantizer

        value = getattr(quantizer, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "TurboQuant",
    "TurboQuantConfig",
    "get_block_metadata_table",
    "get_gb10_fp8_status",
    "get_graph_eviction_advisor",
    "get_prefix_pin_manager",
    "get_strata_cache_shadow",
    "get_tier_cache_bridge",
    "install_gb10_fp8_rescue",
]
__version__ = "2.4.2"


def get_block_metadata_table():
    from aither_kvcache.block_metadata import get_block_metadata_table

    return get_block_metadata_table()


def get_prefix_pin_manager():
    from aither_kvcache.block_metadata import get_prefix_pin_manager

    return get_prefix_pin_manager()


def get_tier_cache_bridge():
    from aither_kvcache.tier_cache_bridge import get_tier_cache_bridge

    return get_tier_cache_bridge()


def get_strata_cache_shadow():
    from aither_kvcache.strata_shadow import get_strata_cache_shadow

    return get_strata_cache_shadow()


def get_graph_eviction_advisor():
    from aither_kvcache.eviction_advisor import get_graph_eviction_advisor

    return get_graph_eviction_advisor()


def install_gb10_fp8_rescue(force: bool = False) -> bool:
    from .gb10_fp8_rescue import install_gb10_fp8_rescue

    return install_gb10_fp8_rescue(force=force)


def get_gb10_fp8_status() -> dict:
    from .gb10_fp8_rescue import get_gb10_fp8_status

    return get_gb10_fp8_status()
