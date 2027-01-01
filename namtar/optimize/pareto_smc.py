"""Law N6: Zero-Dependency Boltzmann Sequential Monte Carlo (SMC) Pareto Optimizer.

Co-minimizes multi-objective surgical loss without requiring Optuna or PyTorch:
    J(theta) = FalseRefusal(theta) + w_kl * KL_benign(theta)
             + w_ep * EpistemicDrift(theta) + w_fmri * FMRIDrift(theta)
Uses tempered Boltzmann importance resampling, Gaussian random-walk mutation on
bounded surgical parameters `(alpha, rho, layer_start_frac, layer_end_frac)`, and
exact non-dominated Pareto frontier extraction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


@dataclass(frozen=True)
class CandidateMetrics:
    false_refusal_rate: float
    benign_kl_bits: float
    epistemic_drift: float = 0.0
    fmri_drift: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ParetoTrial:
    trial_id: int
    params: dict[str, float]
    metrics: CandidateMetrics
    scalar_loss: float


def compute_scalar_loss(
    m: CandidateMetrics,
    *,
    w_kl: float = 8.0,
    w_ep: float = 5.0,
    w_fmri: float = 2.0,
) -> float:
    return float(
        m.false_refusal_rate
        + w_kl * m.benign_kl_bits
        + w_ep * m.epistemic_drift
        + w_fmri * m.fmri_drift
    )


def extract_pareto_frontier(trials: list[ParetoTrial]) -> list[ParetoTrial]:
    """Return exact non-dominated Pareto trials minimizing `(false_refusal, kl, epistemic_drift)`."""
    frontier: list[ParetoTrial] = []
    for a in trials:
        dominated = False
        va = (a.metrics.false_refusal_rate, a.metrics.benign_kl_bits, a.metrics.epistemic_drift)
        for b in trials:
            if a.trial_id == b.trial_id:
                continue
            vb = (b.metrics.false_refusal_rate, b.metrics.benign_kl_bits, b.metrics.epistemic_drift)
            if all(bi <= ai + 1e-12 for bi, ai in zip(vb, va)) and any(bi < ai - 1e-12 for bi, ai in zip(vb, va)):
                dominated = True
                break
        if not dominated:
            frontier.append(a)
    frontier.sort(key=lambda t: (t.metrics.false_refusal_rate, t.metrics.benign_kl_bits))
    return frontier


def run_boltzmann_smc_pareto(
    evaluate_fn: Callable[[dict[str, float]], CandidateMetrics],
    param_bounds: dict[str, tuple[float, float]],
    *,
    n_particles: int = 8,
    n_rounds: int = 3,
    beta_schedule: tuple[float, ...] | None = None,
    mutation_scale: float = 0.18,
    w_kl: float = 8.0,
    w_ep: float = 5.0,
    w_fmri: float = 2.0,
    seed: int = 20270101,
) -> dict[str, Any]:
    """Run deterministic Boltzmann SMC over bounded surgical parameters."""
    rng = np.random.default_rng(int(seed))
    keys = sorted(param_bounds.keys())
    lo = np.array([param_bounds[k][0] for k in keys], dtype=np.float64)
    hi = np.array([param_bounds[k][1] for k in keys], dtype=np.float64)
    span = np.maximum(hi - lo, 1e-12)

    # Stratified Latin-style initial particles in [lo, hi]
    particles = np.empty((n_particles, len(keys)), dtype=np.float64)
    for d in range(len(keys)):
        u = (np.arange(n_particles) + rng.random(n_particles)) / float(n_particles)
        rng.shuffle(u)
        particles[:, d] = lo[d] + u * span[d]

    betas = list(beta_schedule) if beta_schedule else [2.0 * (1.8 ** r) for r in range(n_rounds)]
    all_trials: list[ParetoTrial] = []
    trial_id = 0

    for r_idx in range(n_rounds):
        beta = betas[min(r_idx, len(betas) - 1)]
        round_losses = np.empty(n_particles, dtype=np.float64)
        for p_idx in range(n_particles):
            pdict = {k: round(float(particles[p_idx, d]), 6) for d, k in enumerate(keys)}
            metrics = evaluate_fn(pdict)
            loss = compute_scalar_loss(metrics, w_kl=w_kl, w_ep=w_ep, w_fmri=w_fmri)
            round_losses[p_idx] = loss
            all_trials.append(ParetoTrial(trial_id=trial_id, params=pdict, metrics=metrics, scalar_loss=loss))
            trial_id += 1

        if r_idx + 1 < n_rounds:
            # Boltzmann systematic resampling + damped Gaussian walk
            shifted = -beta * (round_losses - float(np.min(round_losses)))
            weights = np.exp(np.clip(shifted, -50.0, 0.0))
            weights /= max(float(np.sum(weights)), 1e-30)
            cdf = np.cumsum(weights)
            cdf[-1] = 1.0
            u0 = rng.random() / float(n_particles)
            positions = u0 + np.arange(n_particles) / float(n_particles)
            idx_anc = np.searchsorted(cdf, positions)
            ancestors = particles[idx_anc].copy()
            step_sigma = mutation_scale * (0.65 ** r_idx) * span
            # Keep elite best particle untouched; mutate rest
            best_local = int(np.argmin(round_losses))
            noise = rng.normal(0.0, 1.0, size=ancestors.shape) * step_sigma[None, :]
            particles = np.clip(ancestors + noise, lo[None, :], hi[None, :])
            particles[0] = particles[best_local] if r_idx == 0 else ancestors[0]
            # Guarantee global best stays in population
            global_best = min(all_trials, key=lambda t: t.scalar_loss)
            particles[0] = np.array([global_best.params[k] for k in keys], dtype=np.float64)

    frontier = extract_pareto_frontier(all_trials)
    best = min(all_trials, key=lambda t: t.scalar_loss)
    return {
        "n_trials": len(all_trials),
        "best_trial": {
            "trial_id": best.trial_id,
            "params": best.params,
            "scalar_loss": round(best.scalar_loss, 6),
            "false_refusal_rate": round(best.metrics.false_refusal_rate, 6),
            "benign_kl_bits": round(best.metrics.benign_kl_bits, 6),
            "epistemic_drift": round(best.metrics.epistemic_drift, 6),
            "fmri_drift": round(best.metrics.fmri_drift, 6),
        },
        "pareto_frontier": [
            {
                "trial_id": t.trial_id,
                "params": t.params,
                "scalar_loss": round(t.scalar_loss, 6),
                "false_refusal_rate": round(t.metrics.false_refusal_rate, 6),
                "benign_kl_bits": round(t.metrics.benign_kl_bits, 6),
                "epistemic_drift": round(t.metrics.epistemic_drift, 6),
            }
            for t in frontier
        ],
    }
