"""Namtar Cybernetic Purity Hero Customizer (pure CPU, 0.0 MB GPU VRAM).

Stamps any target model identifier and verified telemetry onto the canonical
NAMTAR PURIFIED (ABLITERATED -> PURIFIED) master hero artwork, and optionally
renders an exact 1280x640 (2:1) GitHub Repository Social Preview / X card.

Usage:
  python scripts/render_purified_hero.py \
      --model "QWEN4-35B-A3B" \
      --metrics "11.69 MB (16.3x)  |  PPL 1.909  |  Q_ep < 3.3e-17" \
      --out qwen4_35b_namtar_purified_hero.jpg

  python scripts/render_purified_hero.py \
      --github-social \
      --out docs/assets/namtar_github_social_preview.png
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ["HIP_VISIBLE_DEVICES"] = "-1"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["ROCR_VISIBLE_DEVICES"] = "-1"

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASE = REPO_ROOT / "docs" / "assets" / "namtar_purified_hero.jpg"


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\bahnschrift.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\bahnschrift.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if os.path.exists(path):
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _draw_tracked_centered(
    draw: ImageDraw.ImageDraw,
    center_x: float,
    y: float,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, ...],
    tracking: float = 2.0,
) -> tuple[float, float]:
    widths = [draw.textlength(ch, font=font) for ch in text]
    total_w = sum(widths) + tracking * max(0, len(text) - 1)
    x = center_x - total_w / 2.0
    for ch, w in zip(text, widths):
        draw.text((x, y), ch, font=font, fill=fill)
        x += w + tracking
    return center_x - total_w / 2.0, center_x + total_w / 2.0


def render_model_hero(
    base_path: Path,
    out_path: Path,
    model_label: str,
    metrics_label: str,
    standard_label: str = "CYBERNETIC PURITY STANDARD v1.0",
) -> Path:
    im = Image.open(base_path).convert("RGB")
    w, h = im.size
    arr = np.asarray(im, dtype=np.float32).copy()

    # Seamlessly clear only the existing thin subtitle band (y=694..724 in 756p coords)
    # using the clean obsidian gradient sampled right above and below it.
    y0 = int(round(h * (694.0 / 756.0)))
    y1 = int(round(h * (728.0 / 756.0)))
    x0 = int(round(w * 0.22))
    x1 = int(round(w * 0.78))
    top_row = arr[max(0, y0 - 2), x0:x1, :]
    bot_row = arr[min(h - 1, y1 + 2), x0:x1, :]
    for y in range(y0, y1):
        t = (y - y0) / max(1, (y1 - y0 - 1))
        arr[y, x0:x1, :] = (1.0 - t) * top_row + t * bot_row

    base_rgba = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")

    # Render crisp glowing model + metrics line directly beneath NAMTAR PURIFIED
    scale = h / 756.0
    font_model = _load_font(max(14, int(round(19 * scale))), bold=True)
    font_sub = _load_font(max(10, int(round(11.5 * scale))), bold=False)

    line1 = f"{model_label.strip().upper()}  //  {metrics_label.strip()}" if metrics_label.strip() else model_label.strip().upper()
    cx = w / 2.0
    y_model = h * (692.0 / 756.0)
    y_std = h * (727.0 / 756.0)

    # Subtle cryogenic cyan glow layer for the model customization line
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    x_left, x_right = _draw_tracked_centered(
        gdraw, cx, y_model, line1, font_model, fill=(0, 229, 255, 190), tracking=1.6 * scale
    )
    glow = glow.filter(ImageFilter.GaussianBlur(radius=4.0 * scale))

    # Crisp foreground layer
    fg = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    fdraw = ImageDraw.Draw(fg)
    # Render model prefix in bright cyan-tinted platinum and separator/metrics cleanly
    if "  //  " in line1:
        parts = line1.split("  //  ", 1)
        left_txt = parts[0]
        sep_txt = "  //  "
        right_txt = parts[1]
        trk = 1.6 * scale
        total_w = sum(fdraw.textlength(ch, font=font_model) for ch in line1) + trk * max(0, len(line1) - 1)
        cur_x = cx - total_w / 2.0
        for seg, col in [
            (left_txt, (0, 232, 255, 255)),
            (sep_txt, (100, 140, 170, 230)),
            (right_txt, (238, 246, 255, 255)),
        ]:
            for ch in seg:
                fdraw.text((cur_x, y_model), ch, font=font_model, fill=col)
                cur_x += fdraw.textlength(ch, font=font_model) + trk
    else:
        _draw_tracked_centered(fdraw, cx, y_model, line1, font_model, fill=(0, 232, 255, 255), tracking=1.6 * scale)

    # Subtle hairline divider + Cybernetic Purity standard tag below
    line_y = y_model + 28.0 * scale
    fdraw.line(
        [(max(x_left - 8 * scale, w * 0.14), line_y), (min(x_right + 8 * scale, w * 0.86), line_y)],
        fill=(0, 229, 255, 95),
        width=max(1, int(round(1.0 * scale))),
    )
    _draw_tracked_centered(
        fdraw, cx, y_std, standard_label.upper(), font_sub, fill=(148, 168, 192, 220), tracking=3.2 * scale
    )

    out_im = Image.alpha_composite(Image.alpha_composite(base_rgba, glow), fg).convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() in (".jpg", ".jpeg"):
        out_im.save(out_path, quality=95, subsampling=0)
    else:
        out_im.save(out_path)
    return out_path


def render_github_social_preview(
    base_path: Path,
    out_path: Path,
    target_w: int = 1280,
    target_h: int = 640,
) -> Path:
    """Frame the canonical 16:9 hero cleanly into exact 1280x640 (2:1) GitHub/X Social Preview.

    Preserves 100% aspect ratio (zero circular-ring distortion, zero label cropping)
    by seamlessly extending the horizontal laser beam on the right and fading the
    left crimson edge smoothly into the cleanroom obsidian void.
    """
    im = Image.open(base_path).convert("RGB")
    src_w, src_h = im.size
    new_h = target_h
    new_w = int(round(src_w * (target_h / src_h)))
    scaled = im.resize((new_w, new_h), Image.Resampling.LANCZOS)
    s_arr = np.asarray(scaled, dtype=np.float32)

    canvas = np.zeros((target_h, target_w, 3), dtype=np.float32)
    # Fill cleanroom obsidian void sampled from corners
    void_col = np.array([3.0, 6.0, 12.0], dtype=np.float32)
    canvas[:, :, :] = void_col

    pad_l = (target_w - new_w) // 2
    pad_r = target_w - new_w - pad_l

    # Extend right horizontal beam cleanly using the rightmost 6-column profile
    if pad_r > 0:
        right_edge = s_arr[:, -6:, :].mean(axis=1, keepdims=True)
        canvas[:, pad_l + new_w :, :] = np.repeat(right_edge, pad_r, axis=1)

    # Extend left edge organically via soft mirrored filament fade (zero horizontal streaks)
    if pad_l > 0:
        mirror_w = min(pad_l, new_w)
        mirrored = s_arr[:, :mirror_w, :][:, ::-1, :].copy()
        if mirror_w < pad_l:
            padded = np.repeat(void_col[None, None, :], target_h, axis=0)
            padded = np.repeat(padded, pad_l, axis=1)
            padded[:, pad_l - mirror_w :, :] = mirrored
            mirrored = padded
        fade = np.linspace(0.0, 1.0, pad_l, dtype=np.float32)[None, :, None] ** 1.8
        canvas[:, :pad_l, :] = (1.0 - fade) * void_col + fade * mirrored

    # Place full uncropped hero centered
    canvas[:, pad_l : pad_l + new_w, :] = s_arr

    out_im = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8), mode="RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() in (".jpg", ".jpeg"):
        out_im.save(out_path, quality=95, subsampling=0)
    else:
        out_im.save(out_path)
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Namtar Cybernetic Purity hero & social preview renderer")
    ap.add_argument("--base", type=Path, default=DEFAULT_BASE, help="Master ABLITERATED -> PURIFIED hero image")
    ap.add_argument("--out", type=Path, required=True, help="Output image path (.jpg or .png)")
    ap.add_argument("--model", type=str, default="", help="Model name to stamp (e.g. QWEN4-35B-A3B)")
    ap.add_argument("--metrics", type=str, default="", help="Verified metrics strip")
    ap.add_argument("--standard", type=str, default="CYBERNETIC PURITY STANDARD v1.0", help="Footer standard text")
    ap.add_argument("--github-social", action="store_true", help="Render exact 1280x640 (2:1) GitHub/X social preview")
    args = ap.parse_args()

    if args.github_social and not args.model:
        out = render_github_social_preview(args.base, args.out)
    elif args.github_social and args.model:
        tmp = args.out.with_suffix(".tmp_hero.png")
        render_model_hero(args.base, tmp, args.model, args.metrics, args.standard)
        out = render_github_social_preview(tmp, args.out)
        tmp.unlink(missing_ok=True)
    else:
        if not args.model:
            raise SystemExit("Pass --model <NAME> or --github-social")
        out = render_model_hero(args.base, args.out, args.model, args.metrics, args.standard)
    print(f"RENDERED: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
