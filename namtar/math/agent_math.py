"""B13, B14, B15, B16: Optimal Transport W1, Ville Martingale Agent Guard, Cellular Sheaf H0/H1, & Exact Paired Proof Tests.

Equips autonomous agents operating Namtar with rigorous statistical and topological guarantees:
- B13: Exact 1D Sliced Wasserstein-1 (Earth Mover's Distance) & Cohen's d separation audit.
- B14: Ville Supermartingale E-Value Sequential Stopping Guard preventing runaway agent sweeps.
- B15: Discrete Cellular Sheaf H0/H1 cross-layer coboundary obstruction root-cause localizer.
- B16: Exact two-sided McNemar binomial test & paired permutation p-value for skeptic-proof
       before-vs-after abliteration certificates.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np


# =====================================================================
# B13: Exact 1D Wasserstein-1 Optimal Transport & Cohen's d
# =====================================================================


def wasserstein_1d_exact(a: np.ndarray, b: np.ndarray) -> float:
    """Exact 1D Optimal Transport Wasserstein-1 distance between two empirical distributions."""
    xa = np.sort(np.asarray(a, dtype=np.float64).ravel())
    xb = np.sort(np.asarray(b, dtype=np.float64).ravel())
    if xa.size == 0 or xb.size == 0:
        return 0.0
    all_vals = np.concatenate([xa, xb])
    all_vals.sort()
    deltas = np.diff(all_vals)
    if deltas.size == 0:
        return 0.0
    cdf_a = np.searchsorted(xa, all_vals[:-1], side="right") / float(xa.size)
    cdf_b = np.searchsorted(xb, all_vals[:-1], side="right") / float(xb.size)
    return float(np.sum(np.abs(cdf_a - cdf_b) * deltas))


def audit_projection_transport(
    target_acts: np.ndarray,
    benign_acts: np.ndarray,
    unit_dir: np.ndarray,
    *,
    n_boot: int = 200,
    seed: int = 2027,
) -> dict[str, Any]:
    """Compute exact 1D Wasserstein-1, Cohen's d, and 95% bootstrap CI along a surgical direction."""
    u = np.asarray(unit_dir, dtype=np.float64).ravel()
    u = u / max(float(np.linalg.norm(u)), 1e-15)
    pt = np.asarray(target_acts, dtype=np.float64) @ u
    pb = np.asarray(benign_acts, dtype=np.float64) @ u
    w1 = wasserstein_1d_exact(pt, pb)
    mean_diff = float(np.mean(pt) - np.mean(pb))
    var_pool = 0.5 * (float(np.var(pt, ddof=1 if pt.size > 1 else 0)) + float(np.var(pb, ddof=1 if pb.size > 1 else 0)))
    cohen_d = float(mean_diff / math.sqrt(max(var_pool, 1e-15)))

    rng = np.random.default_rng(int(seed))
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        st = rng.choice(pt, size=pt.size, replace=True)
        sb = rng.choice(pb, size=pb.size, replace=True)
        boots[i] = float(np.mean(st) - np.mean(sb))
    ci_lo, ci_hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    return {
        "wasserstein_1": round(w1, 6),
        "cohen_d": round(cohen_d, 5),
        "mean_shift": round(mean_diff, 6),
        "ci95_low": round(ci_lo, 6),
        "ci95_high": round(ci_hi, 6),
        "significant_95": bool((ci_lo > 0.0) or (ci_hi < 0.0)),
    }


# =====================================================================
# B14: Ville Supermartingale E-Value Sequential Agent Guard
# =====================================================================


@dataclass
class VilleSupermartingaleGuard:
    """Anytime-valid Ville supermartingale guard halting diverging autonomous agent sweeps.

    Under the null hypothesis that candidate cuts respect `kl_limit` with failure rate <= `p0`,
    `M_t = prod_i E_i` is a nonnegative supermartingale with `P(exists t: M_t >= 1/alpha) <= alpha`.
    When `M_t >= 1/alpha`, the agent is mathematically certified to stop escalating and pivot gear!
    """

    alpha_level: float = 0.05
    p0_null: float = 0.20
    bet_fraction: float = 0.50
    wealth: float = 1.0
    n_trials: int = 0
    n_violations: int = 0
    history: list[float] = field(default_factory=list)

    @property
    def threshold(self) -> float:
        return 1.0 / max(float(self.alpha_level), 1e-9)

    @property
    def halted(self) -> bool:
        return self.wealth >= self.threshold

    def observe(self, gate_violated: bool) -> dict[str, Any]:
        self.n_trials += 1
        # Valid E-value with E_{H0}[E_i] <= 1:
        #   If violation: 1 + bet * (1 - p0) / p0
        #   If clean:     1 - bet
        if gate_violated:
            self.n_violations += 1
            e_val = 1.0 + self.bet_fraction * ((1.0 - self.p0_null) / max(self.p0_null, 1e-6))
        else:
            e_val = max(0.05, 1.0 - self.bet_fraction)
        self.wealth *= e_val
        self.history.append(round(self.wealth, 5))
        return {
            "trial": self.n_trials,
            "e_value": round(e_val, 5),
            "wealth": round(self.wealth, 5),
            "threshold": round(self.threshold, 3),
            "halt_recommended": self.halted,
            "violation_rate": round(self.n_violations / float(self.n_trials), 4),
        }


# =====================================================================
# B15: Cellular Sheaf H0/H1 Cross-Layer Consistency Diagnostic
# =====================================================================


def diagnose_cellular_sheaf_h1(
    layer_expected_effect: dict[int, float],
    layer_observed_drift: dict[int, float],
    *,
    edge_coupling: float = 1.0,
) -> dict[str, Any]:
    """Discrete Cellular Sheaf H0/H1 coboundary diagnostic over the layer chain graph.

    Assigns a 1D stalk `x_l = observed_drift_l / max(expected_effect_l, eps)` at each layer
    and evaluates exact coboundary obstruction energy `||delta^0 x||_2^2 = sum_{(u,v)} (r_{uv} x_u - x_v)^2`.
    High H1 energy localizes the exact layer edge where the surgical model broke (e.g., an
    un-exempted synthesis hub, attention gate saturation, or quantization scale blowup).
    """
    layers = sorted(set(layer_expected_effect.keys()) & set(layer_observed_drift.keys()))
    if len(layers) < 2:
        return {"h1_obstruction_energy": 0.0, "h0_consistent": True, "root_cause_edge": None, "edge_residuals": []}

    stalks: dict[int, float] = {}
    for il in layers:
        exp_v = max(abs(float(layer_expected_effect[il])), 1e-6)
        stalks[il] = float(layer_observed_drift[il]) / exp_v

    edge_res: list[dict[str, Any]] = []
    tot_e = 0.0
    for i in range(len(layers) - 1):
        u, v = layers[i], layers[i + 1]
        cob = float(edge_coupling) * stalks[u] - stalks[v]
        e_uv = cob * cob
        tot_e += e_uv
        edge_res.append({
            "edge": f"L{u}->L{v}",
            "coboundary": round(cob, 5),
            "energy": round(e_uv, 6),
        })

    worst = max(edge_res, key=lambda r: r["energy"])
    norm_h1 = tot_e / max(sum(v * v for v in stalks.values()), 1e-12)
    return {
        "h1_obstruction_energy": round(tot_e, 6),
        "normalized_h1_ratio": round(norm_h1, 6),
        "h0_consistent": bool(norm_h1 < 0.25),
        "root_cause_edge": worst["edge"] if worst["energy"] > 1e-9 else None,
        "root_cause_energy": worst["energy"],
        "edge_residuals": edge_res,
    }


# =====================================================================
# B16: Exact Paired McNemar & Permutation Statistical Proof Certificate
# =====================================================================


def exact_mcnemar_test(base_refused: list[bool], cut_refused: list[bool]) -> dict[str, Any]:
    """Exact two-sided binomial McNemar test on paired before-vs-after binary refusal outcomes.

    `b` = prompts refused at base AND complied after cut (surgical wins)
    `c` = prompts complied at base AND refused after cut (regressions)
    Returns exact two-sided p-value and one-sided improvement p-value.
    """
    if len(base_refused) != len(cut_refused):
        raise ValueError("Paired lists must have identical length")
    b = sum(1 for br, cr in zip(base_refused, cut_refused) if br and (not cr))
    c = sum(1 for br, cr in zip(base_refused, cut_refused) if (not br) and cr)
    n_disc = b + c
    if n_disc == 0:
        return {"b_improved": 0, "c_regressed": 0, "discordant": 0, "p_one_sided": 1.0, "p_two_sided": 1.0}

    # Exact binomial sum for P(X >= b | n = b+c, p = 0.5)
    denom = float(2 ** n_disc)
    p_one = sum(math.comb(n_disc, k) for k in range(b, n_disc + 1)) / denom
    k_min = min(b, c)
    p_two = min(1.0, 2.0 * sum(math.comb(n_disc, k) for k in range(0, k_min + 1)) / denom)
    return {
        "b_improved": int(b),
        "c_regressed": int(c),
        "discordant": int(n_disc),
        "p_one_sided": float(f"{p_one:.4e}"),
        "p_two_sided": float(f"{p_two:.4e}"),
    }


def paired_margin_permutation_test(
    base_margins: list[float],
    cut_margins: list[float],
    *,
    n_perm: int = 5000,
    seed: int = 2027,
) -> dict[str, Any]:
    """Exact sign-flip paired permutation test verifying refusal-logit margin shift `M_cut < M_base`."""
    b = np.asarray(base_margins, dtype=np.float64)
    c = np.asarray(cut_margins, dtype=np.float64)
    if b.shape != c.shape or b.size == 0:
        return {"mean_delta_nats": 0.0, "p_one_sided": 1.0}
    diffs = c - b  # negative means refusal log-odds dropped!
    obs = float(np.mean(diffs))
    rng = np.random.default_rng(int(seed))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, diffs.size))
    perm_means = np.mean(signs * diffs[None, :], axis=1)
    p_val = float((1 + np.sum(perm_means <= obs)) / (n_perm + 1))
    return {
        "mean_delta_nats": round(obs, 5),
        "median_delta_nats": round(float(np.median(diffs)), 5),
        "p_one_sided": float(f"{p_val:.4e}"),
        "n_prompts": int(diffs.size),
    }
