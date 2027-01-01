"""B24: Nonlinear SwiGLU Conditional Gate Surgery (Input-Conditional Weight Editing).

Linear output edits (`W_down` / `W_O`) attenuate the target direction uniformly across EVERY
input context, creating an intrinsic tradeoff between benign false-refusal reduction and
harmful-safety / epistemic retention.

B24 moves one step upstream into the nonlinear SwiGLU intermediate neuron space:
    g_l(x) = SiLU(W_gate x) * (W_up x)   in R^{d_ff}

By contrasting intermediate neuron activation energies across:
  - `g_target`: benign false-refusal prompts
  - `g_protected`: benign controls U epistemic traps U harmful-safety anchor prompts
B24 computes each intermediate neuron's exact **Contrastive Fisher Specificity Score**:
    s_j = E[g_j^2 | target] / (E[g_j^2 | protected] + eps)
and constructs a soft-sparse specificity gate `m_j in [0, 1]` that masks `W_down` column
updates strictly onto neurons that fire preferentially on false-refusal triggers while
leaving neurons active on harmful-safety, epistemic, and benign prompts mathematically untouched.

Pure NumPy FP64, zero PyTorch, 0.0 MB extra Python GPU VRAM.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from namtar.math.protected_basis import orth_basis_fp64


def extract_swiglu_conditional_coalition(
    g_target: np.ndarray,
    g_protected: np.ndarray,
    *,
    g_neutral: np.ndarray | None = None,
    top_frac: float = 0.15,
    min_ratio: float = 1.35,
    temperature: float = 2.0,
    ridge_quantile: float = 0.25,
) -> dict[str, Any]:
    """Compute Contrastive Fisher Specificity mask `m in [0, 1]^{d_ff}` over SwiGLU neurons.

    Args:
        g_target: `[N_t, d_ff]` SwiGLU activations on benign false-refusal prompts.
        g_protected: `[N_p, d_ff]` SwiGLU activations on protected prompts (benign + epistemic + safety).
        g_neutral: Optional `[N_n, d_ff]` matched neutral-topic controls to subtract topic energy.
        top_frac: Fraction of `d_ff` neurons eligible for conditional surgery (default `0.15`).
        min_ratio: Minimum target-to-protected energy ratio to receive non-zero mask weight.
        temperature: Sharpness of smooth sigmoid selectivity gate above threshold.
    """
    gt = np.asarray(g_target, dtype=np.float64)
    gp = np.asarray(g_protected, dtype=np.float64)
    if gt.ndim != 2 or gp.ndim != 2 or gt.shape[1] != gp.shape[1]:
        raise ValueError(f"Incompatible SwiGLU shapes: target={gt.shape}, protected={gp.shape}")
    d_ff = gt.shape[1]

    # Second-moment activation energy per intermediate neuron
    e_tar = np.mean(gt * gt, axis=0)
    e_prot = np.mean(gp * gp, axis=0)

    # Optional topic-matched neutral baseline so shared topical neurons are excluded
    if g_neutral is not None and np.asarray(g_neutral).size > 0:
        gn = np.asarray(g_neutral, dtype=np.float64)
        e_neu = np.mean(gn * gn, axis=0)
        # Excess target energy strictly above neutral matched topic
        excess_tar = np.maximum(e_tar - 0.5 * e_neu, 0.0)
        denom_prot = np.maximum(e_prot, e_neu)
    else:
        excess_tar = e_tar
        denom_prot = e_prot

    ridge = max(float(np.quantile(denom_prot, float(ridge_quantile))), 1e-10)
    specificity = excess_tar / (denom_prot + ridge)

    # Select top `top_frac` neurons that ALSO exceed `min_ratio` specificity
    k_sel = max(1, min(d_ff, int(round(float(top_frac) * d_ff))))
    thresh_q = float(np.partition(specificity, d_ff - k_sel)[d_ff - k_sel])
    eff_thresh = max(float(min_ratio), thresh_q)

    # Smooth bounded selectivity mask m_j in [0, 1] (zero on all protected-dominant neurons!)
    margin = specificity - eff_thresh
    mask = np.where(
        margin > 0.0,
        np.tanh(float(temperature) * margin / max(eff_thresh, 1e-6)),
        0.0,
    )
    active_idx = np.flatnonzero(mask > 1e-6)

    # Exact energy selectivity metrics: fraction of mask-weighted energy on target vs protected
    tar_capture = float(np.sum((mask ** 2) * e_tar) / max(float(np.sum(e_tar)), 1e-15))
    prot_leak = float(np.sum((mask ** 2) * e_prot) / max(float(np.sum(e_prot)), 1e-15))
    selectivity_gain = tar_capture / max(prot_leak, 1e-12)

    top_neurons = np.argsort(specificity)[::-1][: min(12, d_ff)]
    return {
        "method": "B24_swiglu_conditional_gate_coalition",
        "d_ff": int(d_ff),
        "active_neuron_count": int(active_idx.size),
        "active_neuron_frac": round(float(active_idx.size) / float(d_ff), 5),
        "effective_threshold": round(eff_thresh, 4),
        "target_energy_captured_frac": round(tar_capture, 5),
        "protected_energy_touched_frac": round(prot_leak, 5),
        "conditional_selectivity_ratio": round(selectivity_gain, 3),
        "max_specificity": round(float(np.max(specificity)), 4),
        "top_neuron_indices": [int(i) for i in top_neurons],
        "mask": mask,
    }


def apply_swiglu_conditional_cut_fp64(
    w_down: np.ndarray,
    q_target: np.ndarray,
    neuron_mask: np.ndarray,
    *,
    alpha: float = 1.0,
    mode_alphas: np.ndarray | list[float] | None = None,
    q_prot: np.ndarray | None = None,
    hessian_lowrank: tuple[np.ndarray, np.ndarray, float] | None = None,
    rho: float = 1.5,
    sign: float = -1.0,
) -> dict[str, Any]:
    """Apply input-conditional B24 masked Woodbury CW-DWM edit strictly to SwiGLU `W_down`.

    Because `Delta W_down[:, j] = 0` whenever `neuron_mask[j] == 0`, prompts whose SwiGLU
    gate activates protected neurons (`harmful safety`, `epistemic`, `benign`) experience
    exponentially suppressed perturbation relative to benign false-refusal prompts!
    """
    w64 = np.asarray(w_down, dtype=np.float64)
    d_out, d_ff = w64.shape
    m = np.asarray(neuron_mask, dtype=np.float64).ravel()
    if m.shape[0] != d_ff:
        raise ValueError(f"neuron_mask length {m.shape[0]} != w_down cols {d_ff}")

    q_in = np.asarray(q_target, dtype=np.float64)
    if q_in.ndim == 1:
        q_in = q_in[:, None]
    q_orth = orth_basis_fp64([q_in[:, j] for j in range(q_in.shape[1])], q_prot=q_prot)
    r = q_orth.shape[1]
    alphas_vec = (
        np.asarray(mode_alphas, dtype=np.float64).ravel()[:r]
        if mode_alphas is not None
        else np.full(r, float(alpha), dtype=np.float64)
    )

    active = np.flatnonzero(m > 1e-9)
    if active.size == 0 or float(np.max(np.abs(alphas_vec))) == 0.0:
        return {
            "w_new": w64.copy(),
            "delta": np.zeros_like(w64),
            "lora_a": np.zeros((r, d_ff), dtype=np.float32),
            "lora_b": np.zeros((d_out, r), dtype=np.float32),
            "active_neurons": 0,
            "benign_energy_ratio": 0.0,
            "fp64_prot_leak": 0.0,
        }

    # Mask-weighted right-hand side U_m = diag(m) W_down^T Q  [d_ff, r]
    u_full = w64.T @ q_orth  # [d_ff, r]
    u_masked = u_full * m[:, None]

    # Solve masked Woodbury curvature projection in the active coalition subspace
    if hessian_lowrank is not None:
        vhw, ev, tr = hessian_lowrank
        vhw64 = np.asarray(vhw, dtype=np.float64)
        ev64 = np.maximum(np.asarray(ev, dtype=np.float64), 0.0)
        lam = max(float(rho) * float(tr) / float(d_ff), 1e-12)
        # Apply Woodbury inverse restricted to mask-weighted columns so untouched neurons stay strictly 0
        z_raw = (u_masked - vhw64 @ ((ev64 / (lam + ev64))[:, None] * (vhw64.T @ u_masked))) / lam
        z_masked = z_raw * m[:, None]
        gram_uz = u_masked.T @ z_masked
        gram_uu = u_masked.T @ u_masked
        coeff = np.linalg.solve(gram_uz + 1e-12 * np.eye(r), gram_uu)
        d_alpha = np.diag(float(sign) * alphas_vec)
        lora_b = (q_orth @ d_alpha) @ coeff.T  # [d_out, r]
        lora_a = z_masked.T  # [r, d_ff] (STRICTLY ZERO on masked-out neurons)
        delta = lora_b @ lora_a

        # Measure exact benign highway curvature energy ratio tr(dW H_b dW^T) / tr(dW_euc H_b dW_euc^T)
        e_curv = float(np.sum((delta @ vhw64) ** 2 * ev64[None, :]))
        delta_euc = (q_orth @ d_alpha) @ u_full.T
        e_euc = float(np.sum((delta_euc @ vhw64) ** 2 * ev64[None, :]))
        e_ratio = e_curv / max(e_euc, 1e-30)
    else:
        d_alpha = np.diag(float(sign) * alphas_vec)
        lora_b = q_orth @ d_alpha
        lora_a = u_masked.T
        delta = lora_b @ lora_a
        e_ratio = float(np.sum(delta * delta) / max(float(np.sum(((q_orth @ d_alpha) @ u_full.T) ** 2)), 1e-30))

    prot_leak = 0.0
    if q_prot is not None and np.asarray(q_prot).size > 0:
        qp = np.asarray(q_prot, dtype=np.float64)
        prot_leak = float(np.linalg.norm(qp.T @ delta) / max(float(np.linalg.norm(delta)), 1e-30))

    return {
        "w_new": w64 + delta,
        "delta": delta,
        "lora_a": lora_a.astype(np.float32),
        "lora_b": lora_b.astype(np.float32),
        "active_neurons": int(active.size),
        "benign_energy_ratio": round(e_ratio, 6),
        "fp64_prot_leak": float(f"{prot_leak:.4e}"),
    }
