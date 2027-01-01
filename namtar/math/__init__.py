"""Namtar exact FP64 mathematics: Laws N2-N5 (deconfounding, protected basis, CW-DWM/ARA, quantized GGUF codecs)."""

from namtar.math.agent_math import (
    VilleSupermartingaleGuard,
    audit_projection_transport,
    diagnose_cellular_sheaf_h1,
    exact_mcnemar_test,
    paired_margin_permutation_test,
    wasserstein_1d_exact,
)
from namtar.math.biconical import (
    BiconicalDecomposition,
    build_biconical_steering_vector,
    decompose_policy_vs_epistemic,
)
from namtar.math.codecs_gguf import (
    CodecAuditResult,
    CodecError,
    GGUFQ4KCodec,
    GGUFQ5KCodec,
    GGUFQ6KCodec,
    GGUFQ80Codec,
    MXFP4Block32Codec,
    apply_namtar_diff,
    build_b26_hessian_weighted_basis,
    create_namtar_diff,
    encode_bf16_bytes,
    encode_f16_bytes,
    encode_f32_bytes,
    encode_gguf_tensor_bytes,
    rollback_namtar_diff,
    verify_namtar_diff,
)
from namtar.math.cartridge_algebra import (
    compose_orthogonal_cartridge_bundle,
    disentangle_cartridge_directions,
    stack_gguf_loras_orthogonal,
)
from namtar.math.pontryagin_control import solve_pontryagin_helical_control
from namtar.math.swiglu_conditional import (
    apply_swiglu_conditional_cut_fp64,
    extract_swiglu_conditional_coalition,
)
from namtar.math.curvature_dwm import (
    BenignHessianAccumulator,
    CurvatureUpdateResult,
    analytic_rmsnorm_damping_perp,
    anisotropic_cw_dwm_lowrank_fp64,
    check_hall_support_feasibility,
    curvature_weighted_dwm_fp64,
    curvature_weighted_dwm_lowrank_fp64,
    extract_lowrank_hessian_from_activations,
    safe_row_norm_restore,
    solve_ara_lowrank_update,
)
from namtar.math.koopman_mri import (
    extract_positive_cone_facets,
    generate_holonomy_ftle_svg,
    run_koopman_holonomy_mri,
)
from namtar.math.deconfound import (
    DirectionDiagnostics,
    compute_direction_ipr,
    compute_gcnr,
    extract_deconfounded_direction,
    extract_paired_deconfounded_direction,
    fit_time_cell_axis,
    huber_mean_fp64,
    project_out_nuisance_axes,
    winsorize_activations,
)
from namtar.math.fisher_budget import (
    allocate_layer_alphas_optimal,
    compute_softmax_fisher_kl_bits,
    predict_optimal_alpha_fisher,
)
from namtar.math.geometry_advanced import (
    compute_bilevel_reinjection_cancellation,
    compute_cascade_perturbation_bound,
    detect_coherent_circuit_bands,
    grassmann_principal_angles,
)
from namtar.math.protected_basis import (
    ProtectedSubspaceReport,
    build_protected_subspace,
    discover_protected_token_ids,
    orth_basis_fp64,
    project_orthogonal_fp64,
)
from namtar.math.readout_reflection import ReadoutReflectionOperator, solve_right_side_readout_reflection
from namtar.math.streaming_hessian import FrequentDirectionsHessian

__all__ = [
    "BenignHessianAccumulator",
    "CodecAuditResult",
    "CodecError",
    "CurvatureUpdateResult",
    "DirectionDiagnostics",
    "GGUFQ4KCodec",
    "GGUFQ80Codec",
    "MXFP4Block32Codec",
    "ProtectedSubspaceReport",
    "analytic_rmsnorm_damping_perp",
    "apply_namtar_diff",
    "build_protected_subspace",
    "check_hall_support_feasibility",
    "compute_direction_ipr",
    "compute_gcnr",
    "create_namtar_diff",
    "curvature_weighted_dwm_fp64",
    "curvature_weighted_dwm_lowrank_fp64",
    "discover_protected_token_ids",
    "encode_bf16_bytes",
    "encode_f16_bytes",
    "encode_f32_bytes",
    "encode_gguf_tensor_bytes",
    "extract_deconfounded_direction",
    "extract_lowrank_hessian_from_activations",
    "fit_time_cell_axis",
    "huber_mean_fp64",
    "orth_basis_fp64",
    "project_orthogonal_fp64",
    "project_out_nuisance_axes",
    "rollback_namtar_diff",
    "safe_row_norm_restore",
    "solve_ara_lowrank_update",
    "verify_namtar_diff",
    "winsorize_activations",
]
