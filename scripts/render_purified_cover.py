"""Namtar Purified (Cybernetic Purity) 1280x640 Cover Generator (pure CPU).

Matches the signature chamfered editorial cover architecture of the PhaseAttn /
PhaseQwen4 ecosystem (1280x640, 2:1, exact Hugging Face / GitHub / X card),
re-themed in Cybernetic Purity (cleanroom obsidian + cryogenic ice-cyan #00e5ff
+ precision emerald #34d399) around the canonical ABLITERATED -> PURIFIED prism
artwork. Change --model / --size / --chip* to stamp any future Purified release
in seconds.

Example (new Purified model):
  python scripts/render_purified_cover.py \
      --prefix Purified --model Qwen4 --size 35B-A3B \
      --badge "NAMTAR PURIFIED // APACHE-2.0" \
      --headline "16.3x Smaller LoRA," --headline-accent "Beats Stock PPL" \
      --subline "QR-SVD Denoised | Helical Q_ep < 3.3e-17 | 0 Base Bytes" \
      --chip1 "11.69|MB|16.3X SMALLER (R=16)" \
      --chip2 "1.909|PPL|BEATS STOCK (1.953)" \
      --chip3 "5/6|0/8|EPISTEMIC / BOUNDARY" \
      --footer "huggingface.co/unifiedenergy11/Qwen4-35B-A3B-Namtar-Purified-LoRA" \
      --out purified_qwen4_cover.png
"""
from __future__ import annotations

import argparse
import base64
import html
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE = REPO_ROOT / "docs" / "assets" / "namtar_purified_prism_base.jpg"


def _find_browser() -> str:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        shutil.which("msedge") or "",
        shutil.which("google-chrome") or "",
        shutil.which("chromium") or "",
    ]
    for cand in candidates:
        if cand and os.path.exists(cand):
            return cand
    raise FileNotFoundError("No Chromium/Edge executable found for headless 1280x640 cover rendering.")


def _parse_chip(raw: str) -> tuple[str, str, str]:
    parts = raw.split("|")
    if len(parts) != 3:
        raise ValueError(f"Chip must have format 'VALUE|UNIT|LABEL', got: {raw!r}")
    return parts[0].strip(), parts[1].strip(), parts[2].strip()


def build_cover_html(
    base_img: Path,
    prefix: str,
    model: str,
    size_tag: str,
    badge: str,
    headline: str,
    headline_accent: str,
    subline: str,
    chips: list[tuple[str, str, str]],
    footer: str,
    title_size_px: int | None = None,
) -> str:
    mime = "image/png" if base_img.suffix.lower() == ".png" else "image/jpeg"
    b64 = base64.b64encode(base_img.read_bytes()).decode("ascii")
    data_uri = f"data:{mime};base64,{b64}"

    total_chars = len(prefix) + len(model)
    if title_size_px is None:
        if total_chars <= 11:
            title_size_px = 74
        elif total_chars <= 14:
            title_size_px = 64
        elif total_chars <= 17:
            title_size_px = 54
        else:
            title_size_px = 46

    chip_html = []
    for val, unit, lbl in chips:
        unit_span = f'<span class="u"> {html.escape(unit)}</span>' if unit else ""
        chip_html.append(
            f'<div class="chip">'
            f'<div class="chip-val">{html.escape(val)}{unit_span}</div>'
            f'<div class="chip-lbl">{html.escape(lbl)}</div>'
            f"</div>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1280px;
    height: 640px;
    overflow: hidden;
    background: #03060c;
    font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
    color: #f8fafc;
  }}
  .canvas {{
    position: relative;
    width: 1280px;
    height: 640px;
    overflow: hidden;
    background:
      radial-gradient(circle at 76% 50%, rgba(0, 229, 255, 0.10) 0%, rgba(3, 6, 12, 0.0) 52%),
      radial-gradient(circle at 46% 50%, rgba(244, 63, 94, 0.07) 0%, rgba(3, 6, 12, 0.0) 40%),
      #03060c;
  }}
  .micro-grid {{
    position: absolute;
    inset: 0;
    background-image:
      linear-gradient(to right, rgba(56, 189, 248, 0.045) 1px, transparent 1px),
      linear-gradient(to bottom, rgba(56, 189, 248, 0.045) 1px, transparent 1px);
    background-size: 40px 40px;
    pointer-events: none;
  }}
  /* Right visual stage holding the full ABLITERATED -> Prism -> PURIFIED graphic */
  .prism-stage {{
    position: absolute;
    left: 552px;
    top: 122px;
    width: 712px;
    height: 396px;
    display: flex;
    align-items: center;
    justify-content: center;
    mix-blend-mode: screen;
  }}
  .prism-img {{
    width: 712px;
    height: 356px;
    object-fit: cover;
    display: block;
    filter: contrast(1.06) saturate(1.06);
    -webkit-mask-image:
      linear-gradient(90deg, transparent 0%, rgba(0,0,0,0.88) 7%, #000 15%, #000 100%),
      linear-gradient(180deg, transparent 0%, #000 8%, #000 94%, transparent 100%);
    -webkit-mask-composite: source-in;
    mask-image:
      linear-gradient(90deg, transparent 0%, rgba(0,0,0,0.88) 7%, #000 15%, #000 100%),
      linear-gradient(180deg, transparent 0%, #000 8%, #000 94%, transparent 100%);
    mask-composite: intersect;
  }}
  .prism-reticle-top {{
    position: absolute;
    left: 588px;
    top: 52px;
    right: 42px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-family: Consolas, "Cascadia Code", monospace;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    color: rgba(148, 163, 184, 0.55);
    z-index: 2;
  }}
  .prism-reticle-top .rule {{
    flex: 1;
    height: 1px;
    margin: 0 14px;
    background: linear-gradient(90deg, rgba(244, 63, 94, 0.45), rgba(0, 229, 255, 0.55));
  }}
  .prism-reticle-bot {{
    position: absolute;
    left: 588px;
    bottom: 44px;
    right: 42px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-family: Consolas, "Cascadia Code", monospace;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.8px;
    color: rgba(125, 211, 252, 0.62);
    z-index: 2;
  }}
  .prism-reticle-bot .rule {{
    flex: 1;
    height: 1px;
    margin: 0 14px;
    background: linear-gradient(90deg, rgba(30, 58, 82, 0.6), rgba(0, 229, 255, 0.45));
  }}
  /* Signature chamfered frame border + glowing cyan top laser (PhaseAttn house lineage) */
  .frame-border {{
    position: absolute;
    inset: 16px;
    border: 1px solid rgba(0, 229, 255, 0.34);
    pointer-events: none;
    z-index: 4;
    clip-path: polygon(0 18px, 18px 0, 100% 0, 100% calc(100% - 18px), calc(100% - 18px) 100%, 0 100%);
  }}
  .top-laser {{
    position: absolute;
    top: 16px;
    left: 34px;
    width: 390px;
    height: 3px;
    background: linear-gradient(90deg, #00e5ff 0%, #34d399 58%, transparent 100%);
    box-shadow: 0 0 16px rgba(0, 229, 255, 0.9);
    z-index: 5;
  }}
  .right-beam-accent {{
    position: absolute;
    right: 16px;
    top: 298px;
    width: 3px;
    height: 44px;
    background: linear-gradient(180deg, transparent, #00e5ff, #ffffff, #00e5ff, transparent);
    box-shadow: 0 0 18px rgba(0, 229, 255, 0.95);
    z-index: 5;
  }}
  .content {{
    position: relative;
    z-index: 3;
    width: 590px;
    height: 640px;
    padding: 52px 0 42px 52px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .badge {{
    display: inline-flex;
    align-items: center;
    gap: 10px;
    width: fit-content;
    padding: 7px 16px;
    background: rgba(6, 18, 28, 0.88);
    border: 1px solid rgba(0, 229, 255, 0.55);
    border-left: 4px solid #00e5ff;
    font-family: Consolas, "Cascadia Code", monospace;
    font-size: 12.5px;
    font-weight: 700;
    letter-spacing: 1.8px;
    color: #7dd3fc;
    text-transform: uppercase;
    clip-path: polygon(0 0, calc(100% - 10px) 0, 100% 10px, 100% 100%, 0 100%);
  }}
  .dot {{
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #00e5ff;
    box-shadow: 0 0 10px #00e5ff;
  }}
  .title-block {{
    margin-top: -2px;
  }}
  .title {{
    font-size: {title_size_px}px;
    font-weight: 900;
    line-height: 0.98;
    letter-spacing: -1.6px;
    color: #ffffff;
    text-shadow: 0 4px 28px rgba(0, 0, 0, 0.9);
    white-space: nowrap;
  }}
  .title .cyan {{
    color: #00e5ff;
    text-shadow: 0 0 24px rgba(0, 229, 255, 0.62), 0 0 6px rgba(165, 243, 252, 0.45);
  }}
  .model-sub {{
    margin-top: 12px;
    display: flex;
    align-items: center;
    gap: 14px;
    font-family: Consolas, "Cascadia Code", monospace;
    font-size: 23px;
    font-weight: 700;
    letter-spacing: 3.4px;
    color: #dbeafe;
  }}
  .slash-bar {{
    width: 54px;
    height: 4px;
    background: linear-gradient(90deg, #00e5ff, #34d399);
    transform: skewX(-28deg);
    box-shadow: 0 0 12px rgba(0, 229, 255, 0.85);
  }}
  .headline {{
    font-size: 27px;
    font-weight: 800;
    line-height: 1.24;
    color: #f1f5f9;
    letter-spacing: -0.3px;
    text-shadow: 0 2px 18px rgba(0,0,0,0.9);
  }}
  .headline .accent {{
    color: #34d399;
    text-shadow: 0 0 14px rgba(52, 211, 153, 0.35);
  }}
  .subline {{
    margin-top: 8px;
    font-family: Consolas, "Cascadia Code", monospace;
    font-size: 13.5px;
    color: #94a3b8;
    letter-spacing: 0.25px;
  }}
  .metrics {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 11px;
    width: 528px;
  }}
  .chip {{
    background: rgba(7, 15, 24, 0.90);
    border: 1px solid rgba(0, 229, 255, 0.34);
    border-left: 3px solid #00e5ff;
    padding: 11px 12px;
    clip-path: polygon(0 0, calc(100% - 10px) 0, 100% 10px, 100% 100%, 0 100%);
  }}
  .chip-val {{
    font-family: Consolas, "Cascadia Code", monospace;
    font-size: 19.5px;
    font-weight: 800;
    color: #ffffff;
    line-height: 1.1;
  }}
  .chip-val .u {{
    font-size: 12px;
    color: #34d399;
  }}
  .chip-lbl {{
    margin-top: 5px;
    font-family: Consolas, "Cascadia Code", monospace;
    font-size: 9.8px;
    font-weight: 700;
    letter-spacing: 0.8px;
    color: #94a3b8;
    text-transform: uppercase;
  }}
  .footer {{
    font-family: Consolas, "Cascadia Code", monospace;
    font-size: 12.2px;
    color: #7dd3fc;
    letter-spacing: 0.45px;
    white-space: nowrap;
  }}
  .footer strong {{
    color: #e2e8f0;
  }}
</style>
</head>
<body>
  <div class="canvas">
    <div class="micro-grid"></div>
    <div class="frame-border"></div>
    <div class="top-laser"></div>
    <div class="right-beam-accent"></div>

    <div class="prism-reticle-top">
      <span>STAGE 01..05 // PURE-CPU REFINERY</span>
      <span class="rule"></span>
      <span>SHA-256 SEALED</span>
    </div>

    <div class="prism-stage">
      <img class="prism-img" src="{data_uri}" alt="NAMTAR PURIFIED ABLITERATED to PURIFIED" />
    </div>

    <div class="prism-reticle-bot">
      <span>0 BASE BYTES MUTATED</span>
      <span class="rule"></span>
      <span>0.0 MB PYTHON GPU VRAM</span>
    </div>

    <div class="content">
      <div class="badge"><span class="dot"></span>{html.escape(badge)}</div>

      <div class="title-block">
        <div class="title">{html.escape(prefix)}<span class="cyan">{html.escape(model)}</span></div>
        <div class="model-sub"><span class="slash-bar"></span>{html.escape(size_tag)}</div>
      </div>

      <div>
        <div class="headline">{html.escape(headline)} <span class="accent">{html.escape(headline_accent)}</span></div>
        <div class="subline">{html.escape(subline)}</div>
      </div>

      <div class="metrics">
        {"".join(chip_html)}
      </div>

      <div class="footer"><strong>{html.escape(footer)}</strong></div>
    </div>
  </div>
</body>
</html>
"""


def render_cover(html_content: str, out_path: Path, scale: float = 1.0) -> Path:
    browser = _find_browser()
    out_path = out_path.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="namtar_cover_") as tmp:
        tmp_dir = Path(tmp)
        html_file = tmp_dir / "cover.html"
        prof_dir = tmp_dir / "prof"
        html_file.write_text(html_content, encoding="utf-8")
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--disable-extensions",
            f"--force-device-scale-factor={scale}",
            f"--user-data-dir={prof_dir}",
            f"--screenshot={out_path}",
            "--window-size=1280,640",
            html_file.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not out_path.exists():
            raise RuntimeError(f"Headless cover render failed (rc={res.returncode}): {res.stderr[:400]}")
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Render 1280x640 Cybernetic Purity cover card (Phase house style)")
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE, help="Canonical ABLITERATED->PURIFIED prism artwork")
    ap.add_argument("--prefix", type=str, default="Purified", help="White title prefix (e.g. Purified or Namtar)")
    ap.add_argument("--model", type=str, required=True, help="Cyan title model name (e.g. Qwen4, Gemma4, Purified)")
    ap.add_argument("--size", type=str, required=True, help="Slashed model subtitle (e.g. 35B-A3B)")
    ap.add_argument("--badge", type=str, default="NAMTAR PURIFIED // CYBERNETIC PURITY v1.0")
    ap.add_argument("--headline", type=str, required=True)
    ap.add_argument("--headline-accent", type=str, default="")
    ap.add_argument("--subline", type=str, required=True)
    ap.add_argument("--chip1", type=str, required=True, help="VALUE|UNIT|LABEL")
    ap.add_argument("--chip2", type=str, required=True, help="VALUE|UNIT|LABEL")
    ap.add_argument("--chip3", type=str, required=True, help="VALUE|UNIT|LABEL")
    ap.add_argument("--footer", type=str, required=True, help="Repo URL footer")
    ap.add_argument("--title-size", type=int, default=None, help="Optional explicit title px size")
    ap.add_argument("--scale", type=float, default=1.0, help="Device scale factor (1.0=1280x640, 2.0=2560x1280)")
    ap.add_argument("--out", type=Path, required=True, help="Output PNG path")
    args = ap.parse_args()

    chips = [_parse_chip(args.chip1), _parse_chip(args.chip2), _parse_chip(args.chip3)]
    doc = build_cover_html(
        base_img=args.base,
        prefix=args.prefix,
        model=args.model,
        size_tag=args.size,
        badge=args.badge,
        headline=args.headline,
        headline_accent=args.headline_accent,
        subline=args.subline,
        chips=chips,
        footer=args.footer,
        title_size_px=args.title_size,
    )
    out = render_cover(doc, args.out, scale=args.scale)
    print(f"RENDERED_COVER: {out} ({out.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
