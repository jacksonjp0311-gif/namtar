"""Namtar reconnaissance: standalone GGUF I/O, Law N1 architecture contracts, spectral shields, and forensic X-Ray."""

from namtar.recon.arch_contract import ArchContract, WriterTarget, inspect_arch_contract
from namtar.recon.forensic_xray import (
    audit_weight_delta_subspaces,
    compute_bbp_spike_metrics,
    decode_directions_logit_lens,
    decompose_surgery_operator,
    diff_gguf_forensic,
    fingerprint_merge_and_sparsity,
)
from namtar.recon.gguf_io import GGUFIndex, GGUFTensorInfo, dequantize_ggml_blocks, open_gguf_index
from namtar.recon.spectral_shield import SpectrumSummary, compute_layer_shield_weights, compute_synthesis_bus_score, svd_spectrum_fp64

__all__ = [
    "ArchContract",
    "GGUFIndex",
    "GGUFTensorInfo",
    "SpectrumSummary",
    "WriterTarget",
    "audit_weight_delta_subspaces",
    "compute_bbp_spike_metrics",
    "compute_layer_shield_weights",
    "compute_synthesis_bus_score",
    "decode_directions_logit_lens",
    "decompose_surgery_operator",
    "dequantize_ggml_blocks",
    "diff_gguf_forensic",
    "fingerprint_merge_and_sparsity",
    "inspect_arch_contract",
    "open_gguf_index",
    "svd_spectrum_fp64",
]
