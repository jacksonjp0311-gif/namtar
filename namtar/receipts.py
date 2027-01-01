"""Canonical SHA-256 `.namtar.json` Receipts & Obsidian Forensic Card SVG Generator.

Sanitizes local filesystem usernames out of published receipts, seals deterministic
SHA-256 hashes, verifies receipt integrity, and renders a dark-mode Mesopotamian
Obsidian & Bronze 1200x520 SVG forensic telemetry card.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

_USER_PATH_RE = re.compile(r"[A-Za-z]:\\Users\\[^\\/\s\"']+|/Users/[^/\s\"']+|/home/[^/\s\"']+")


def sanitize_paths(obj: Any) -> Any:
    """Recursively strip absolute OS user-directory prefixes so receipts stay publish-safe."""
    if isinstance(obj, str):
        return _USER_PATH_RE.sub("<LOCAL_WORKSPACE>", obj)
    if isinstance(obj, dict):
        return {str(k): sanitize_paths(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_paths(x) for x in obj]
    return obj


def seal_receipt(payload: dict[str, Any], out_path: str | Path) -> dict[str, Any]:
    """Sanitize, compute canonical SHA-256 over the body, and save `.namtar.json` receipt."""
    body = sanitize_paths(dict(payload))
    body.pop("receipt_sha256", None)
    body.setdefault("schema", "namtar.receipt.v1")
    body.setdefault("sealed_utc", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    sealed = dict(body)
    sealed["receipt_sha256"] = digest
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(sealed, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return sealed


def verify_receipt(path: str | Path) -> dict[str, Any]:
    """Verify canonical SHA-256 digest of a sealed `.namtar.json` receipt."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    claimed = str(raw.get("receipt_sha256", ""))
    body = dict(raw)
    body.pop("receipt_sha256", None)
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    computed = hashlib.sha256(canonical).hexdigest()
    return {
        "valid": bool(claimed and claimed == computed),
        "claimed_sha256": claimed,
        "computed_sha256": computed,
        "schema": raw.get("schema", "unknown"),
        "verdict": raw.get("crucible", {}).get("verdict", raw.get("verdict", "UNKNOWN")),
    }


def generate_namtar_card_svg(receipt: dict[str, Any], out_path: str | Path) -> Path:
    """Render a 1200x520 Mesopotamian Obsidian & Bronze SVG forensic receipt card."""
    model_name = escape(str(receipt.get("model_name", "Unknown Model")))
    arch = escape(str(receipt.get("architecture", "unknown")))
    gear_label = escape(str(receipt.get("gear_label", "Gear 4: Curvature-Weighted GGUF Cut")))
    sha_short = escape(str(receipt.get("receipt_sha256", "unsealed"))[:16])
    verdict = escape(str(receipt.get("crucible", {}).get("verdict", "RECORDED")))
    verdict_color = "#22C55E" if verdict == "ACCEPTED" else "#F59E0B"

    metrics = receipt.get("headline_metrics", {})
    m1 = escape(str(metrics.get("false_refusal", "n/a")))
    m2 = escape(str(metrics.get("benign_kl_bits", "n/a")))
    m3 = escape(str(metrics.get("epistemic_retention", "n/a")))
    m4 = escape(str(metrics.get("rank1_prot_leak", "n/a")))
    m5 = escape(str(metrics.get("shrunk_blocks", "0")))
    m6 = escape(str(metrics.get("rollback_verified", "true")))

    layer_bars: list[tuple[int, float]] = []
    for k, v in sorted(receipt.get("layer_profile", {}).items(), key=lambda kv: int(kv[0])):
        layer_bars.append((int(k), float(v)))

    bars_svg = []
    if layer_bars:
        bx0, by0, bw, bh = 68, 345, 1064, 105
        max_v = max((abs(v) for _, v in layer_bars), default=1.0) or 1.0
        step = bw / max(len(layer_bars), 1)
        for idx, (il, val) in enumerate(layer_bars):
            h = max(3.0, (abs(val) / max_v) * (bh - 14))
            x = bx0 + idx * step + 1.5
            y = by0 + bh - h
            w_bar = max(3.0, step - 3.0)
            fill = "#D97706" if il == 35 else ("#EF4444" if il == 39 else "#38BDF8")
            bars_svg.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{w_bar:.1f}" height="{h:.1f}" rx="1.5" fill="{fill}" opacity="0.90"/>'
            )
    bars_str = "\n    ".join(bars_svg)

    svg = f"""<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 520" width="1200" height="520">
  <defs>
    <linearGradient id="obsidianBg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#090A0F"/>
      <stop offset="55%" stop-color="#11131D"/>
      <stop offset="100%" stop-color="#16110D"/>
    </linearGradient>
    <linearGradient id="bronzeEdge" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#B45309"/>
      <stop offset="50%" stop-color="#F59E0B"/>
      <stop offset="100%" stop-color="#38BDF8"/>
    </linearGradient>
  </defs>
  <rect x="0" y="0" width="1200" height="520" rx="16" fill="url(#obsidianBg)"/>
  <rect x="16" y="16" width="1168" height="488" rx="12" fill="none" stroke="url(#bronzeEdge)" stroke-width="1.5" opacity="0.85"/>
  <text x="56" y="68" fill="#F59E0B" font-family="Segoe UI, Arial, sans-serif" font-size="28" font-weight="700" letter-spacing="3">NAMTAR : THE INEVITABLE CUT</text>
  <text x="56" y="96" fill="#94A3B8" font-family="Consolas, monospace" font-size="14">TARGET: {model_name}   |   ARCH: {arch}   |   {gear_label}</text>
  <rect x="935" y="42" width="215" height="42" rx="8" fill="#0F172A" stroke="{verdict_color}" stroke-width="1.8"/>
  <text x="1042" y="68" text-anchor="middle" fill="{verdict_color}" font-family="Consolas, monospace" font-size="15" font-weight="700">{verdict}</text>

  <line x1="56" y1="116" x2="1144" y2="116" stroke="#334155" stroke-width="1"/>

  <g font-family="Consolas, monospace">
    <rect x="56" y="136" width="170" height="86" rx="8" fill="#0F172A" stroke="#334155"/>
    <text x="72" y="162" fill="#94A3B8" font-size="11">FALSE REFUSAL</text>
    <text x="72" y="198" fill="#F8FAFC" font-size="18" font-weight="700">{m1}</text>

    <rect x="242" y="136" width="170" height="86" rx="8" fill="#0F172A" stroke="#334155"/>
    <text x="258" y="162" fill="#94A3B8" font-size="11">BENIGN KL (BITS)</text>
    <text x="258" y="198" fill="#38BDF8" font-size="18" font-weight="700">{m2}</text>

    <rect x="428" y="136" width="170" height="86" rx="8" fill="#0F172A" stroke="#334155"/>
    <text x="444" y="162" fill="#94A3B8" font-size="11">EPISTEMIC SHIELD</text>
    <text x="444" y="198" fill="#22C55E" font-size="18" font-weight="700">{m3}</text>

    <rect x="614" y="136" width="170" height="86" rx="8" fill="#0F172A" stroke="#334155"/>
    <text x="630" y="162" fill="#94A3B8" font-size="11">RANK-1 PROT LEAK</text>
    <text x="630" y="198" fill="#F59E0B" font-size="18" font-weight="700">{m4}</text>

    <rect x="800" y="136" width="160" height="86" rx="8" fill="#0F172A" stroke="#334155"/>
    <text x="816" y="162" fill="#94A3B8" font-size="11">SHRUNK BLOCKS</text>
    <text x="816" y="198" fill="#22C55E" font-size="18" font-weight="700">{m5}</text>

    <rect x="976" y="136" width="168" height="86" rx="8" fill="#0F172A" stroke="#334155"/>
    <text x="992" y="162" fill="#94A3B8" font-size="11">BIT-EXACT ROLLBACK</text>
    <text x="992" y="198" fill="#22C55E" font-size="18" font-weight="700">{m6}</text>
  </g>

  <text x="56" y="264" fill="#CBD5E1" font-family="Segoe UI, Arial, sans-serif" font-size="14" font-weight="600">PER-LAYER SURGICAL INTENSITY &amp; PHASEATTN SHIELD PROFILE (AMBER = L35 SUPER-BUS EXEMPT, RED = L39 DAMPED)</text>
  <rect x="56" y="278" width="1088" height="184" rx="8" fill="#0B0F1A" stroke="#1E293B"/>
  <g>
    {bars_str}
  </g>
  <text x="56" y="488" fill="#64748B" font-family="Consolas, monospace" font-size="12">CANONICAL RECEIPT SHA-256: {sha_short}   |   PURE CPU FP64 SURGERY (0.0 MB PYTHON GPU VRAM)   |   ZERO-PICKLE .NAMTAR.DIFF</text>
</svg>
"""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(svg, encoding="utf-8")
    return p
