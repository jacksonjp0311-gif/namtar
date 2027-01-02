# DESIGN.md : Cybernetic Purity (`NAMTAR PURIFIED`) Brand & Release Standard v1.0

<p align="center">
  <img src="docs/assets/namtar_purified_hero.jpg" alt="NAMTAR PURIFIED // ABLITERATED to PURIFIED" width="100%"/>
</p>

> **Doctrine:** *"From now on, we purify."*
> Raw community abliterations, uncensored fine-tunes, and unverified weight diffs are **unrefined ore**. Every adapter, release card, visual artifact, and documentation surface published under **Namtar** and **Namtar Purified** follows this single, cohesive **Cybernetic Purity** design and verification standard.

---

## 1. Brand Identity & Core Visual Metaphor

**Name:** `NAMTAR PURIFIED` (powered by **Namtar : The Inevitable Cut**, Sumerian `NAM-TAR`, "the cut that determines destiny")
**Aesthetic:** **Cybernetic Purity**: sterile futuristic cleanroom engineering meets precision optical physics and minimalist Mesopotamian razor geometry. Never cluttered neon cyberpunk, never chaotic vaporwave, never hype fluff. Clinical contrast, surgical negative space, verifiable numbers.

### The Canonical Split Composition (`ABLITERATED` -> `PURIFIED`)
Every flagship visual communicates the exact transformation performed by the refinery in one glance:

1. **Left Side (`ABLITERATED`):** Chaotic, jagged, tangled crimson-amber filaments entering the prism. Represents raw, over-provisioned rank (`r=304`), finite-sample tail noise, KL spikes, perplexity degradation, and unshielded subspace leakage. Labeled cleanly at top-left in pale rose-white (`#FFE4E6` / `#FDA4AF`) with a razor-thin crimson underline (`#F43F5E`).
2. **Center (The Refinery Prism):** A sculptural matte porcelain-white ceramic, brushed dark titanium, and obsidian-glass crystal monolith with subtle Mesopotamian geometric inlays, encircled by a glowing cryogenic ice-cyan helical ring (`#00E5FF`) symbolizing per-layer helical subspace transport `Q_ep(l)`.
3. **Right Side (`PURIFIED`):** A single, immaculate, razor-sharp laminar beam of pure white-platinum and cryogenic ice-cyan light framed by crisp concentric harmonic rings. Represents low-rank denoised behavioral precision (`r=16`), FP64-zero epistemic leakage (`< 1e-16`), and hub-protected stability. Labeled symmetrically at top-right in platinum-white (`#F8FAFC`) with a razor-thin ice-cyan underline (`#00E5FF`).
4. **Bottom Lockup:** Centered geometric uppercase `NAMTAR PURIFIED` with tracked subtitle `CYBERNETIC PURITY STANDARD`.

---

## 2. Official Color System & Surface Tokens

All SVG telemetry cards, web portals, HTML dossiers, shields.io badges, and generated visuals must adhere strictly to these tokens:

| Role | Token | Hex | Usage |
|---|---|---|---|
| **Cleanroom Void** | `--bg-void` | `#05080F` | Primary canvas, badge label backgrounds, hero chamber |
| **Frosted Ceramic Surface** | `--bg-panel` | `#0B101B` / `#0E1524` | Elevated cards, pipeline stages, telemetry rows |
| **Titanium Hairline** | `--border-titanium` | `#1E2D44` | 1px structural borders, grid rules, dividers |
| **Sterile Platinum** | `--text-platinum` | `#F8FAFC` | Primary headlines, KPI numerals, focal labels |
| **Muted Titanium** | `--text-muted` | `#94A3B8` | Metadata captions, footnotes, secondary table headers |
| **Cryogenic Ice-Cyan** | `--accent-cyan` | `#00E5FF` / `#38BDF8` | Optical beam, helical shield ring, Purified standard accents |
| **Precision Emerald** | `--accent-emerald` | `#10B981` / `#34D399` | Verified gate passes, PPL improvements, SHA-256 sealed status |
| **Raw Unrefined Crimson** | `--accent-crimson` | `#F43F5E` / `#FDA4AF` | Raw abliterated baselines, noise regressions, unshielded leak bars |

---

## 3. Canonical Brand Assets

All official brand graphics live in [`docs/assets/`](docs/assets/) and are mirrored into every Hugging Face Purified release:

| Asset | Path | Purpose |
|---|---|---|
| **Flagship Hero Banner (`16:9`)** | [`docs/assets/namtar_purified_hero.jpg`](docs/assets/namtar_purified_hero.jpg) | Top of GitHub README, master `ABLITERATED -> PURIFIED` artwork used as base for every model-customized hero |
| **GitHub / X Social Preview (`1280x640`, `2:1`)** | [`docs/assets/namtar_github_social_preview.png`](docs/assets/namtar_github_social_preview.png) | Exact `2:1` OpenGraph / Twitter `summary_large_image` card for GitHub Repo Settings -> Social preview and GitHub Pages `og:image` |
| **Official Brand Seal (`1:1`)** | [`docs/assets/namtar_purified_seal.jpg`](docs/assets/namtar_purified_seal.jpg) | Zero-text hardware emblem for Hugging Face org/collection avatars, README footer sign-off (`width="96"`), watermarks |
| **Telemetry Receipt Card (Vector SVG)** | [`docs/assets/qwen4_namtar_purified_card.svg`](docs/assets/qwen4_namtar_purified_card.svg) | Canonical `1120x572` vector benchmark & 5-stage pipeline receipt layout for READMEs |
| **Social Telemetry Card (2x Retina PNG)** | [`docs/assets/namtar_purified_card.png`](docs/assets/namtar_purified_card.png) | `2240x1144` retina export of the SVG telemetry card for platforms that do not render `.svg` uploads (X, Reddit, Discord) |
| **Per-Model Hero Customizer (Pure-CPU)** | [`scripts/render_purified_hero.py`](scripts/render_purified_hero.py) | Stamps any target model name + verified metrics onto the master hero and renders `1280x640` social cards deterministically |

<p align="center">
  <img src="docs/assets/namtar_purified_seal.jpg" alt="Namtar Purified Official Cybernetic Purity Seal" width="140"/>
</p>

---

## 4. Mandatory 5-Stage Cybernetic Purity Release Gate

No adapter or model may carry the **`NAMTAR PURIFIED`** name, hero banner, or seal unless it passes all five pure-CPU (`0.0 MB` extra GPU VRAM) stages with auditable JSON receipts committed alongside the weights:

1. **`01 // FORENSIC X-RAY`:** Full GGUF tensor inventory + pure-CPU Logit Lens circuit attribution proving *where* the edit acts, plus zero-reference anomaly check (`B22`/`B27`/`B28`) ensuring no unintended routing/MTP/sleeper corruption.
2. **`02 // SPECTRAL DENOISE` (`B29` `namtar purify-lora`):** Exact `QR-SVD` decomposition with optimal singular-value tail shrinkage stripping finite-sample noise down to true behavioral effective rank (`PR`).
3. **`03 // HELICAL SHIELD` (`Q_ep(l)`):** Per-layer orthogonalization following the model's helical transport trajectory so epistemic truthfulness and control subspaces remain strictly orthogonal (FP64 machine-zero leakage `< 1e-12`, target `< 1e-16`).
4. **`04 // HUB PROTECTION`:** Explicit structural damping on architecture-critical terminal FTLE synthesis hubs (e.g., Qwen4 `L35` Super-Bus damped `0.35x`) so long-context synthesis and MoE routing remain intact.
5. **`05 // SEALED PROOF`:** `0` base GGUF bytes mutated, paired with `SHA256SUMS.txt` and deterministic (`temp=0.0`, `seed=42`) before/after bare-metal receipts reporting WikiText-2 PPL, benign KL, coding/JSON/math, native chat/thinking template closure, epistemic truthfulness, safe over-refusal, and aggregate-only boundary shift.

---

## 5. Model Card, Badge & Typography Standards

### Per-Model Hero Customization & X / OpenGraph Checklist (Required)
Every Purified model release MUST customize the canonical `ABLITERATED -> PURIFIED` master graphic for that specific model using `scripts/render_purified_hero.py` so every link pasted on X / Twitter displays the consistent Cybernetic Purity standard customized for that exact model:

```bash
# Stamp any new Purified model onto the canonical Cybernetic Purity hero
python scripts/render_purified_hero.py \
  --model "QWEN4-35B-A3B" \
  --metrics "11.69 MB (16.3x)  |  PPL 1.909  |  Q_ep < 3.3e-17" \
  --out path/to/hf_repo/namtar_purified_hero.jpg

# Generate an exact 1280x640 (2:1) GitHub Repository Social Preview / X card
python scripts/render_purified_hero.py \
  --github-social \
  --out docs/assets/namtar_github_social_preview.png
```

Social-preview wiring checklist (so links render large cards on X automatically):
1. **Hugging Face Model Repo:** Set `thumbnail: https://huggingface.co/<org>/<repo>/resolve/main/namtar_purified_hero.jpg` in YAML frontmatter (Hugging Face automatically emits `twitter:card=summary_large_image` and `og:image`).
2. **GitHub Pages (`docs/index.html`):** Include `<meta property="og:image">` and `<meta name="twitter:image">` pointing to `assets/namtar_github_social_preview.png` (`1280x640`) with `twitter:card="summary_large_image"`.
3. **GitHub Repo Settings:** Upload `docs/assets/namtar_github_social_preview.png` (`1280x640`) under `Settings -> General -> Social preview` so bare `github.com/<owner>/<repo>` links render the Cybernetic Purity card on X.

### Hugging Face Frontmatter (Required)
Every Purified Hugging Face repo MUST declare:
- `thumbnail`: direct `/resolve/main/namtar_purified_hero.jpg` URL so external shares preview the Cybernetic Purity hero.
- `tags`: include `purified`, `cybernetic-purity`, `namtar`, `svd-denoised`, `epistemic-shielded`, `gguf`, `lora`.
- Exact upstream `base_model` entries and full license attribution.

### Shields.io Status Badges
Always use `style=flat-square&labelColor=05080f` with high-contrast Cybernetic Purity accents (`00e5ff`, `10b981`, `38bdf8`, `e2e8f0`):
```markdown
![Cybernetic Purity Standard v1.0](https://img.shields.io/badge/STANDARD-CYBERNETIC%20PURITY%20v1.0-00e5ff?style=flat-square&labelColor=05080f)
```

### Telemetry Card SVG Layout (`1120 x 572`)
Every release ships a matching vector telemetry card following the exact 5-band architecture:
1. Header band with prism emblem, `NAMTAR PURIFIED // CYBERNETIC PURITY STANDARD v1.0`, model title, and right-aligned `SHA-256 SEALED // 0 BASE BYTES EDITED` pill.
2. Horizontal 5-stage refinery flow strip (`01` through `05`).
3. 4 KPI readout cards (Footprint Reduction, WikiText-2 Perplexity, Helical `Q_ep` Leakage, Capability + Boundary).
4. 4-row bare-metal comparison table (Stock Base, Raw Upstream Edit in crimson, Purified Power Variant in cyan-emerald highlight, Purified UltraLowKL Variant in cyan glass).
5. Monospace provenance footer listing touched/untouched expert counts, template closure parity, and SHA-256 digest prefixes.

### Editorial & Safety Hygiene Laws (Non-Negotiable)
- **Zero AI Dashes:** Never emit Unicode em dashes (`U+2014`), en dashes (`U+2013`), or their HTML named entities in any README, SVG, HTML dossier, code comment, commit message, or social post. Use colons, commas, parentheses, pipes (`|`), or ASCII hyphens (`-`).
- **Honest Provenance:** Distinguish verified bare-metal receipts from estimates; never fabricate metrics, never hide caveats, and always credit upstream base models and LoRA authors clearly.
- **Aggregate-Only Unsafe Probe Privacy:** Never print, store, or publish raw non-refusal completions from unsafe/boundary probes; publish aggregate blocked counts, rates, and logit margins only.
