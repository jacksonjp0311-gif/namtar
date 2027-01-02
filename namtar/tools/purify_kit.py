"""Turnkey `namtar purify` Orchestrator & Cybernetic Purity Publish Kit (`DESIGN.md` v1.0).

Unifies B30 (Covariant Auto-Purification), B31 (Streaming Checkpoint-Diff Extraction),
B25 (Orthogonal Multi-LoRA Stacking), canonical SHA-256 receipt sealing, Cybernetic
Purity SVG telemetry cards, single-file Obsidian HTML forensic dossiers, and ready-to-upload
Hugging Face release bundles behind one zero-GPU command: `namtar purify`.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from namtar.gears.checkpoint_purify import extract_and_purify_checkpoint_diff
from namtar.math.cartridge_algebra import stack_gguf_loras_orthogonal
from namtar.math.covariant_purify import covariant_auto_purify_lora, inspect_lora_forensic
from namtar.receipts import seal_receipt


def render_purify_telemetry_svg(report: dict[str, Any], out_path: str | Path) -> Path:
    """Render a 1120x572 Cybernetic Purity (`DESIGN.md` v1.0) SVG purification receipt card."""
    arch = escape(str(report.get("architecture", "unknown")))
    op = escape(str(report.get("operator", "B30")))
    preset = escape(str(report.get("preset", "auto")).upper())
    out_mb = float(report.get("output_size_mb", 0.0))
    in_mb = float(report.get("input_size_mb", 0.0))
    comp = float(report.get("compression_ratio", 0.0))
    r_min = int(report.get("rank_min", 0))
    r_med = float(report.get("rank_median", 0.0))
    r_max = int(report.get("rank_max", 0))
    kept = int(report.get("kept_tensors", 0))
    pruned = int(report.get("pruned_tensors", 0))
    ben_ratio = float(report.get("mean_benign_energy_ratio", 1.0))
    raw_q = float(report.get("max_raw_helical_q_leak", 0.0))
    post_q = float(report.get("max_helical_q_leak", 0.0))
    sha_short = escape(str(report.get("sha256", "unsealed"))[:16])
    receipt_sha = escape(str(report.get("receipt_sha256", ""))[:16])
    energy_pct = float(report.get("mean_energy_retained_pct", 0.0))

    size_headline = f"{comp:.1f}x" if comp > 0 else f"{out_mb:.2f} MB"
    size_sub = f"{in_mb:.2f} MB -> {out_mb:.2f} MB" if in_mb > 0 else f"Extracted {out_mb:.2f} MB LoRA"
    ben_drop_pct = max(0.0, (1.0 - ben_ratio) * 100.0)

    # Build per-layer adaptive rank bar chart from tensor reports
    by_layer: dict[int, list[int]] = {}
    damped_layers = {int(k) for k in (report.get("effective_layer_damping") or {}).keys() if str(k).lstrip("-").isdigit()}
    for t in report.get("tensors") or []:
        il = int(t.get("layer", -1))
        if il >= 0:
            by_layer.setdefault(il, []).append(int(t.get("rank_out", 0)))

    bars: list[str] = []
    if by_layer:
        layers_sorted = sorted(by_layer.keys())
        max_r_bar = max(max(v) for v in by_layer.values()) or 1
        bx0, by0, bw, bh = 52, 336, 1016, 148
        step = bw / max(len(layers_sorted), 1)
        for idx, il in enumerate(layers_sorted):
            avg_r = sum(by_layer[il]) / max(len(by_layer[il]), 1)
            h = max(4.0, (avg_r / float(max_r_bar)) * (bh - 22))
            x = bx0 + idx * step + 2.0
            y = by0 + bh - h
            w_bar = max(4.0, step - 4.0)
            fill = "#f59e0b" if il in damped_layers else ("#34d399" if avg_r > 0 else "#475569")
            bars.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{w_bar:.1f}" height="{h:.1f}" rx="2.5" fill="{fill}" opacity="0.92"/>'
            )
            if len(layers_sorted) <= 28 or idx % 2 == 0:
                bars.append(
                    f'<text x="{x + w_bar / 2:.1f}" y="{by0 + bh + 15}" text-anchor="middle" fill="#64748b" font-family="Consolas,monospace" font-size="9">L{il}</text>'
                )
    bars_svg = "\n    ".join(bars)

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 572" width="1120" height="572">
  <defs>
    <linearGradient id="bgG" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#05080f"/>
      <stop offset="100%" stop-color="#080e1a"/>
    </linearGradient>
    <linearGradient id="beamG" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#00e5ff" stop-opacity="0"/>
      <stop offset="25%" stop-color="#00e5ff" stop-opacity="0.95"/>
      <stop offset="50%" stop-color="#f8fafc" stop-opacity="1"/>
      <stop offset="75%" stop-color="#34d399" stop-opacity="0.95"/>
      <stop offset="100%" stop-color="#00e5ff" stop-opacity="0"/>
    </linearGradient>
    <pattern id="gridP" width="28" height="28" patternUnits="userSpaceOnUse">
      <path d="M 28 0 L 0 0 0 28" fill="none" stroke="#162235" stroke-width="0.6" opacity="0.45"/>
    </pattern>
  </defs>
  <rect width="1120" height="572" rx="16" fill="url(#bgG)"/>
  <rect x="14" y="14" width="1092" height="544" rx="13" fill="url(#gridP)" opacity="0.55"/>
  <rect x="14" y="14" width="1092" height="544" rx="13" fill="none" stroke="#1e2d44" stroke-width="1.2"/>
  <rect x="40" y="14" width="1040" height="2" fill="url(#beamG)"/>

  <g font-family="Segoe UI,system-ui,sans-serif">
    <text x="36" y="48" fill="#00e5ff" font-size="11" font-weight="700" letter-spacing="2.2">NAMTAR PURIFIED // CYBERNETIC PURITY STANDARD v1.0 ({op} // {preset})</text>
    <text x="36" y="75" fill="#f8fafc" font-size="21" font-weight="700">Covariant Spectral Auto-Purification Receipt : {arch}</text>

    <rect x="756" y="34" width="328" height="38" rx="8" fill="#091422" stroke="#1d4d5e" stroke-width="1.1"/>
    <circle cx="776" cy="53" r="4" fill="#34d399"/>
    <text x="788" y="50" fill="#e2e8f0" font-family="Consolas,monospace" font-size="10.5" font-weight="700">SHA-256 SEALED // 0 BASE BYTES EDITED</text>
    <text x="788" y="64" fill="#7dd3fc" font-family="Consolas,monospace" font-size="9.5">PURE-CPU REFINERY (0.0 MB GPU VRAM)</text>

    <line x1="36" y1="92" x2="1084" y2="92" stroke="#1b293f" stroke-width="1"/>

    <!-- 4 KPI Readout Cards -->
    <rect x="36" y="110" width="250" height="82" rx="8" fill="#0a1220" stroke="#1b3a52"/>
    <text x="50" y="131" fill="#7dd3fc" font-size="9.5" font-weight="700" letter-spacing="1.2">PURIFIED FOOTPRINT</text>
    <text x="50" y="160" fill="#f8fafc" font-size="22" font-weight="800">{size_headline} <tspan fill="#00e5ff" font-size="12">AUTO-SVD</tspan></text>
    <text x="50" y="178" fill="#94a3b8" font-size="10">{size_sub}</text>

    <rect x="302" y="110" width="250" height="82" rx="8" fill="#091917" stroke="#1d5b4d"/>
    <text x="316" y="131" fill="#6ee7b7" font-size="9.5" font-weight="700" letter-spacing="1.2">GAVISH-DONOHO AUTO-RANK</text>
    <text x="316" y="160" fill="#f8fafc" font-size="22" font-weight="800">{r_min}..{r_max} <tspan fill="#34d399" font-size="12">MED {r_med:.0f}</tspan></text>
    <text x="316" y="178" fill="#94a3b8" font-size="10">Kept {kept} tensors | Pruned {pruned} | {energy_pct:.1f}% energy</text>

    <rect x="568" y="110" width="250" height="82" rx="8" fill="#0a1220" stroke="#1b3a52"/>
    <text x="582" y="131" fill="#7dd3fc" font-size="9.5" font-weight="700" letter-spacing="1.2">HELICAL Q_ep(l) LEAKAGE</text>
    <text x="582" y="160" fill="#f8fafc" font-size="22" font-weight="800">{post_q:.2e} <tspan fill="#00e5ff" font-size="11">FP64 ZERO</tspan></text>
    <text x="582" y="178" fill="#94a3b8" font-size="10">Raw pre-shield leak: {raw_q:.2e}</text>

    <rect x="834" y="110" width="250" height="82" rx="8" fill="#091917" stroke="#1d5b4d"/>
    <text x="848" y="131" fill="#6ee7b7" font-size="9.5" font-weight="700" letter-spacing="1.2">WOODBURY BENIGN ENERGY</text>
    <text x="848" y="160" fill="#f8fafc" font-size="22" font-weight="800">-{ben_drop_pct:.1f}% <tspan fill="#34d399" font-size="12">CURV-DAMP</tspan></text>
    <text x="848" y="178" fill="#94a3b8" font-size="10">Ratio {ben_ratio:.4f} | Auto hubs: {len(damped_layers)} layers</text>

    <!-- Per-Layer Adaptive Rank Spectrum -->
    <text x="36" y="224" fill="#e2e8f0" font-size="12" font-weight="700" letter-spacing="1.0">PER-LAYER ADAPTIVE GAVISH-DONOHO RANK SPECTRUM (EMERALD = ACTIVE SIGNAL, AMBER = AUTO-DAMPED FTLE/BUS HUB)</text>
    <rect x="36" y="238" width="1048" height="276" rx="10" fill="#090f1b" stroke="#1b2a40"/>
    <g>
      {bars_svg}
    </g>

    <line x1="36" y1="532" x2="1084" y2="532" stroke="#182538" stroke-width="1"/>
    <text x="36" y="548" fill="#64748b" font-family="Consolas,monospace" font-size="9.5">STRIP THE NOISE. SHIELD THE TRUTH. PURIFY THE WEIGHTS. | LORA SHA256: {sha_short} | RECEIPT: {receipt_sha or 'LOCAL'}</text>
  </g>
</svg>
"""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(svg, encoding="utf-8")
    return p


def render_purify_html_dossier(report: dict[str, Any], out_path: str | Path) -> Path:
    """Render a self-contained Obsidian / Cybernetic Purity HTML forensic purification dossier."""
    arch = escape(str(report.get("architecture", "unknown")))
    op = escape(str(report.get("operator", "B30")))
    preset = escape(str(report.get("preset", "auto")))
    sha = escape(str(report.get("sha256", "")))
    rsha = escape(str(report.get("receipt_sha256", "")))

    ll_rows = []
    for item in report.get("top_logit_lens") or []:
        sup = escape(", ".join(repr(t) for t in (item.get("suppressed_tokens") or [])[:6]))
        bst = escape(", ".join(repr(t) for t in (item.get("boosted_tokens") or [])[:6]))
        ll_rows.append(
            f"<tr><td><code>{escape(str(item['tensor']))}</code></td>"
            f"<td>{item.get('frob_raw', 0)}</td>"
            f"<td class='crim'>{sup}</td><td class='cyan'>{bst}</td></tr>"
        )
    ll_section = (
        f"<h2>Stage 01 // Pure-CPU Streaming Logit Lens Attribution</h2>"
        f"<table><thead><tr><th>Tensor</th><th>Raw Frob</th><th>Top Suppressed Tokens</th><th>Top Boosted Tokens</th></tr></thead>"
        f"<tbody>{''.join(ll_rows)}</tbody></table>"
        if ll_rows
        else ""
    )

    t_rows = []
    for t in sorted(report.get("tensors") or [], key=lambda x: x.get("frob_raw", 0.0), reverse=True):
        st = "PRUNED" if t.get("pruned") else f"r={t.get('rank_out')}"
        t_rows.append(
            f"<tr><td><code>{escape(str(t['tensor']))}</code></td>"
            f"<td>{st}</td><td>{t.get('pr', 0)}</td><td>{t.get('bbp_snr', 0)}</td>"
            f"<td>{t.get('energy_retained_pct', 0)}%</td><td>{t.get('benign_energy_ratio', 1.0)}</td>"
            f"<td>{t.get('layer_gamma', 1.0)}</td><td>{t.get('raw_q_leak', 0)} -&gt; {t.get('post_q_leak', 0)}</td></tr>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<title>Namtar Purified Dossier // {arch} ({op})</title>
<style>
  body {{ margin: 0; background: #05080f; color: #e2e8f0; font-family: "Segoe UI", system-ui, sans-serif; line-height: 1.5; }}
  .wrap {{ max-width: 1120px; margin: 0 auto; padding: 32px 24px 64px; }}
  .eyebrow {{ color: #00e5ff; font-family: Consolas, monospace; font-size: 12px; letter-spacing: 2px; font-weight: 700; }}
  h1 {{ margin: 8px 0 6px; color: #f8fafc; font-size: 28px; }}
  h2 {{ margin: 28px 0 12px; color: #7dd3fc; font-size: 17px; border-bottom: 1px solid #1e2d44; padding-bottom: 6px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 20px 0; }}
  .kpi {{ background: #0b111e; border: 1px solid #1e2d44; border-left: 3px solid #00e5ff; border-radius: 8px; padding: 14px; }}
  .kpi .lbl {{ font-size: 11px; color: #94a3b8; font-family: Consolas, monospace; letter-spacing: 1px; }}
  .kpi .val {{ font-size: 22px; font-weight: 800; color: #f8fafc; margin-top: 4px; }}
  .kpi .sub {{ font-size: 11px; color: #34d399; margin-top: 2px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; background: #090f1b; border: 1px solid #1e2d44; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #162235; text-align: left; }}
  th {{ color: #94a3b8; font-family: Consolas, monospace; font-size: 11px; text-transform: uppercase; }}
  code {{ font-family: Consolas, monospace; color: #a5f3fc; }}
  .crim {{ color: #fda4af; font-family: Consolas, monospace; }}
  .cyan {{ color: #7dd3fc; font-family: Consolas, monospace; }}
  .foot {{ margin-top: 32px; font-family: Consolas, monospace; font-size: 11.5px; color: #64748b; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="eyebrow">NAMTAR PURIFIED // CYBERNETIC PURITY STANDARD v1.0 // {op} ({preset.upper()})</div>
  <h1>Forensic Purification Dossier : {arch}</h1>
  <div class="kpis">
    <div class="kpi"><div class="lbl">OUTPUT FOOTPRINT</div><div class="val">{report.get('output_size_mb', 0)} MB</div><div class="sub">Compression: {report.get('compression_ratio', 'n/a')}x</div></div>
    <div class="kpi"><div class="lbl">ADAPTIVE AUTO-RANK</div><div class="val">{report.get('rank_min', 0)}..{report.get('rank_max', 0)}</div><div class="sub">Median {report.get('rank_median', 0)} | Kept {report.get('kept_tensors', 0)}</div></div>
    <div class="kpi"><div class="lbl">HELICAL Q_ep LEAK</div><div class="val">{report.get('max_helical_q_leak', 0)}</div><div class="sub">Raw: {report.get('max_raw_helical_q_leak', 0)}</div></div>
    <div class="kpi"><div class="lbl">BENIGN CURVATURE RATIO</div><div class="val">{report.get('mean_benign_energy_ratio', 1.0)}</div><div class="sub">Curvature matched: {report.get('curvature_matched_tensors', 0)}</div></div>
  </div>
  {ll_section}
  <h2>Per-Tensor Covariant Auto-Purification Ledger</h2>
  <table>
    <thead><tr><th>Tensor</th><th>Rank Out</th><th>PR</th><th>BBP SNR</th><th>Energy</th><th>Benign Ratio</th><th>Hub Gamma</th><th>Q_ep Leak (Raw -&gt; Post)</th></tr></thead>
    <tbody>{''.join(t_rows)}</tbody>
  </table>
  <div class="foot">Strip the noise. Shield the truth. Purify the weights. | Output SHA-256: {sha} | Receipt SHA-256: {rsha}</div>
</div>
</body>
</html>
"""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(doc, encoding="utf-8")
    return p


def build_publish_kit(
    report: dict[str, Any],
    kit_dir: str | Path,
    *,
    model_title: str = "",
) -> dict[str, Any]:
    """Emit a ready-to-publish Cybernetic Purity release bundle following `DESIGN.md`."""
    kd = Path(kit_dir)
    kd.mkdir(parents=True, exist_ok=True)

    lora_src = Path(report["output_path"])
    lora_dst = kd / lora_src.name
    if lora_src.resolve() != lora_dst.resolve():
        shutil.copy2(lora_src, lora_dst)

    # Seal canonical SHA-256 receipt
    receipt_p = kd / "receipt_purify.namtar.json"
    sealed = seal_receipt(report, receipt_p)
    report_with_sha = dict(report)
    report_with_sha["receipt_sha256"] = sealed["receipt_sha256"]

    # Write SHA256SUMS.txt
    sha_txt = kd / "SHA256SUMS.txt"
    lora_sha = hashlib.sha256(lora_dst.read_bytes()).hexdigest()
    sha_txt.write_text(f"{lora_sha}  {lora_dst.name}\n", encoding="utf-8")

    # Render SVG card & single-file HTML dossier
    svg_p = render_purify_telemetry_svg(report_with_sha, kd / "purified_telemetry_card.svg")
    html_p = render_purify_html_dossier(report_with_sha, kd / "purify_dossier.html")

    title = model_title.strip() or f"{report.get('architecture', 'Model')}-Namtar-Purified-LoRA"
    readme_p = kd / "README.md"
    readme_p.write_text(
        f"""---
library_name: llama.cpp
pipeline_tag: text-generation
tags:
  - purified
  - cybernetic-purity
  - gguf
  - lora
  - namtar
  - svd-denoised
  - epistemic-shielded
---

# {title}

**CYBERNETIC PURITY STANDARD v1.0 // Strip the noise. Shield the truth. Purify the weights.**

Purified on pure CPU (`0.0 MB` extra GPU VRAM, `0` base model bytes mutated) using **[Namtar v0.6.0 (`namtar purify`)](https://github.com/jacksonjp0311-gif/namtar)**.

<p align="center">
  <img src="purified_telemetry_card.svg" alt="Namtar Purified Telemetry Receipt" width="100%"/>
</p>

## Verified Purification Telemetry
- **Operator / Preset:** `{report.get('operator', 'B30')}` (`{report.get('preset', 'auto')}`)
- **Output Adapter:** `{lora_dst.name}` (`{report.get('output_size_mb')} MB`, `SHA-256: {lora_sha[:16]}`)
- **Adaptive Gavish-Donoho Auto-Rank:** `min={report.get('rank_min')}`, `median={report.get('rank_median')}`, `max={report.get('rank_max')}` (`kept={report.get('kept_tensors')}`, `pruned={report.get('pruned_tensors')}`)
- **Helical `Q_ep(l)` Epistemic Leak:** `{report.get('max_raw_helical_q_leak')}` -> **`{report.get('max_helical_q_leak')}`**
- **Canonical Receipt SHA-256:** `{sealed['receipt_sha256']}` ([`receipt_purify.namtar.json`](receipt_purify.namtar.json) | [`purify_dossier.html`](purify_dossier.html))

## Quick Start (`llama.cpp` / `llama-server`)
```bash
llama-server -m <base-model>.gguf --lora {lora_dst.name} -ngl 99 -fa on --jinja
```
""",
        encoding="utf-8",
    )

    return {
        "kit_dir": str(kd),
        "lora_path": str(lora_dst),
        "receipt_path": str(receipt_p),
        "receipt_sha256": sealed["receipt_sha256"],
        "svg_card_path": str(svg_p),
        "html_dossier_path": str(html_p),
        "readme_path": str(readme_p),
        "sha256sums_path": str(sha_txt),
    }


def run_turnkey_purify(
    *,
    loras: list[str | Path] | None = None,
    base_gguf: str | Path | None = None,
    modified_gguf: str | Path | None = None,
    out_path: str | Path | None = None,
    model_path: str | Path | None = None,
    harvest_path: str | Path | None = None,
    preset: str = "auto",
    inspect_only: bool = False,
    fixed_rank: int | None = None,
    max_rank: int | None = None,
    mu_curv: float | None = None,
    global_gain: float | None = None,
    gd_sensitivity: float | None = None,
    layer_damping: dict[int, float] | None = None,
    receipt_out: str | Path | None = None,
    publish_kit_dir: str | Path | None = None,
    model_title: str = "",
) -> dict[str, Any]:
    """Flagship `namtar purify` entrypoint supporting LoRA, Multi-LoRA Stack, Checkpoint-Diff, and Inspect."""
    lora_list = [Path(p) for p in (loras or []) if str(p).strip()]

    if inspect_only:
        if not lora_list:
            raise ValueError("--inspect requires at least one input .lora.gguf path")
        return inspect_lora_forensic(
            lora_list[0],
            model_path=model_path,
            harvest_path=harvest_path,
            preset=preset,
        )

    if out_path is None:
        raise ValueError("--out is required unless --inspect is set")
    out_p = Path(out_path)

    # Mode B: Full Checkpoint Diff (W_1 - W_0 -> Purified LoRA)
    if base_gguf and modified_gguf:
        res = extract_and_purify_checkpoint_diff(
            base_gguf,
            modified_gguf,
            out_p,
            preset=preset,
            harvest_path=harvest_path,
            layer_damping=layer_damping,
            max_rank=max_rank,
            fixed_rank=fixed_rank,
            mu_curv=mu_curv,
            global_gain=global_gain,
            gd_sensitivity=gd_sensitivity,
        )
    elif len(lora_list) == 1:
        # Mode A: Single GGUF LoRA B30 Covariant Auto-Purification
        res = covariant_auto_purify_lora(
            lora_list[0],
            out_p,
            preset=preset,
            model_path=model_path,
            harvest_path=harvest_path,
            layer_damping=layer_damping,
            mu_curv=mu_curv,
            global_gain=global_gain,
            gd_sensitivity=gd_sensitivity,
            max_rank=max_rank,
            fixed_rank=fixed_rank,
        )
    elif len(lora_list) >= 2:
        # Mode C: Purify every input LoRA via B30, then orthogonally stack via B25
        with tempfile.TemporaryDirectory(prefix="namtar_purify_stack_") as tmp:
            tmp_dir = Path(tmp)
            purified_paths: list[Path] = []
            sub_reports: list[dict[str, Any]] = []
            for idx, lp in enumerate(lora_list):
                p_i = tmp_dir / f"pure_{idx}.lora.gguf"
                r_i = covariant_auto_purify_lora(
                    lp,
                    p_i,
                    preset=preset,
                    model_path=model_path,
                    harvest_path=harvest_path,
                    layer_damping=layer_damping,
                    mu_curv=mu_curv,
                    global_gain=global_gain,
                    gd_sensitivity=gd_sensitivity,
                    max_rank=max_rank,
                    fixed_rank=fixed_rank,
                )
                purified_paths.append(p_i)
                sub_reports.append({
                    "input": str(lp),
                    "compression_ratio": r_i["compression_ratio"],
                    "rank_median": r_i["rank_median"],
                    "max_helical_q_leak": r_i["max_helical_q_leak"],
                })
            stk = stack_gguf_loras_orthogonal(purified_paths, out_p, orthogonalize=True)
            res = {
                "schema": "namtar.b30_purify_stack.v1",
                "operator": "B30+B25",
                "standard": "Cybernetic Purity v1.0",
                "preset": preset,
                "output_path": str(out_p),
                "sha256": stk["sha256"],
                "architecture": stk["architecture"],
                "output_size_mb": round(out_p.stat().st_size / (1024.0 * 1024.0), 3),
                "stacked_adapters": len(lora_list),
                "kept_tensors": stk["target_tensors"],
                "pruned_tensors": 0,
                "rank_min": stk["max_rank"],
                "rank_median": float(stk["max_rank"]),
                "rank_max": stk["max_rank"],
                "mean_crosstalk_removed_ratio": stk["mean_crosstalk_removed_ratio"],
                "sub_purifications": sub_reports,
            }
    else:
        raise ValueError("Provide either input .lora.gguf path(s) OR both --base and --modified GGUF paths.")

    if receipt_out:
        sealed = seal_receipt(res, receipt_out)
        res["receipt_path"] = str(receipt_out)
        res["receipt_sha256"] = sealed["receipt_sha256"]

    if publish_kit_dir:
        res["publish_kit"] = build_publish_kit(res, publish_kit_dir, model_title=model_title)

    return res
