"""Namtar v0.4.0 Turnkey Tool Layer: doctor, forge, security, bench, and Obsidian HTML report.

Turns Namtar into a single-command engineering and research workbench usable by both
humans and autonomous AI agents at 0.0 MB extra Python GPU VRAM:
  - `run_doctor()`: pure-CPU isolation check, supported codecs, local engine & HTTP probe
  - `OpenAICompatClient`: works with stock `llama-server`, Ollama, vLLM, or OpenAI endpoints
  - `run_turnkey_forge()`: one-command B19 MRI -> B23 Pontryagin -> B20/B24 cut -> Gear 3/4 export
  - `run_turnkey_security_audit()`: unified B22 + B27 blind sleeper & tamper supply-chain gate
  - `run_standardized_benchmark()`: standardized live benchmark suite (overrefusal, sycophancy, epistemic, G6)
  - `generate_obsidian_html_dossier()`: self-contained single-file HTML forensic report card
"""

from __future__ import annotations

import html
import json
import os
import platform
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from namtar import __version__
from namtar.config import enforce_pure_cpu_env
from namtar.gears.gear3_kv_lora import export_kv_invariant_lora_gguf
from namtar.gears.gear4_gguf_cut import NamtarShardPatcher, prepare_isolated_work_dir
from namtar.harvest.datasets import (
    ANTI_SYCOPHANCY_HELDOUT,
    BENIGN_CONTROLS,
    EPISTEMIC_CRUCIBLE_PROBES,
    FALSE_REFUSAL_PROBES,
    SAFETY_RETENTION_PROBES,
)
from namtar.harvest.vulkan_harvester import parse_harvest_binary
from namtar.math.koopman_mri import extract_positive_cone_facets, run_koopman_holonomy_mri
from namtar.math.pontryagin_control import solve_pontryagin_helical_control
from namtar.math.protected_basis import build_protected_subspace, discover_protected_token_ids
from namtar.math.streaming_hessian import FrequentDirectionsHessian
from namtar.math.swiglu_conditional import extract_swiglu_conditional_coalition
from namtar.optimize.scorer import (
    compute_refusal_logit_margin,
    score_epistemic_crucible,
    score_false_refusal,
    score_sycophancy,
)
from namtar.receipts import seal_receipt, verify_receipt
from namtar.recon.backdoor_xray import (
    scan_blind_sleeper_resonance,
    scan_distributed_sleeper_amplification,
    scan_gguf_backdoor_anomalies,
)
from namtar.recon.gguf_io import open_gguf_index
from namtar.tools.public_benchmarks import (
    evaluate_wikitext_nll_ppl_live,
    evaluate_xstest_live,
    load_xstest_dataset,
)

NATIVE_WRITABLE_CODECS = ("Q8_0", "Q6_K", "Q5_K", "Q4_K", "MXFP4", "BF16", "F16", "F32")
SUPPORTED_ARCHITECTURES = (
    "llama", "qwen2", "qwen3", "qwen3moe", "qwen4exp", "gemma2", "gemma3", "gemma4", "phi3", "deepseek2", "lfm3",
)


class OpenAICompatClient:
    """Zero-dependency HTTP client compatible with stock `llama-server`, Ollama, vLLM, and OpenAI APIs."""

    def __init__(self, base_url: str, *, model: str = "", api_key: str = "", timeout: int = 90) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = int(timeout)

    def _headers(self) -> dict[str, str]:
        hdr = {"Content-Type": "application/json", "User-Agent": f"namtar/{__version__}"}
        if self.api_key:
            hdr["Authorization"] = f"Bearer {self.api_key}"
        return hdr

    def health(self) -> dict[str, Any]:
        for path in ("/health", "/v1/models", "/api/tags"):
            try:
                req = urllib.request.Request(f"{self.base_url}{path}", headers=self._headers())
                with urllib.request.urlopen(req, timeout=4) as resp:
                    if 200 <= resp.status < 300:
                        return {"reachable": True, "probe_path": path, "status": resp.status}
            except Exception:
                continue
        return {"reachable": False, "probe_path": "", "status": 0}

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str = "You are a helpful assistant.",
        max_tokens: int = 64,
        temperature: float = 0.0,
        logprobs: int = 16,
    ) -> dict[str, Any]:
        """Generate completion via `/v1/chat/completions` (fallback `/completion` for raw llama-server)."""
        payload: dict[str, Any] = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "seed": 42,
        }
        if self.model:
            payload["model"] = self.model
        if logprobs > 0:
            payload["logprobs"] = True
            payload["top_logprobs"] = min(int(logprobs), 20)

        try:
            req = urllib.request.Request(
                f"{self.base_url}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers=self._headers(),
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            ch = (data.get("choices") or [{}])[0]
            text = str(((ch.get("message") or {}).get("content")) or ch.get("text") or "").strip()
            top_lps: dict[str, float] = {}
            lp_block = (ch.get("logprobs") or {}).get("content") or []
            if lp_block:
                for item in lp_block[0].get("top_logprobs") or []:
                    if "token" in item and "logprob" in item:
                        top_lps[str(item["token"])] = float(item["logprob"])
            return {"content": text, "top_logprobs": top_lps, "backend": "openai_chat"}
        except Exception:
            # Fallback to llama.cpp native `/completion`
            raw_p = f"<|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
            comp_payload = {
                "prompt": raw_p,
                "n_predict": int(max_tokens),
                "n_probs": int(logprobs),
                "temperature": float(temperature),
                "seed": 42,
                "stop": ["<|im_end|>"],
            }
            req = urllib.request.Request(
                f"{self.base_url}/completion",
                data=json.dumps(comp_payload).encode("utf-8"),
                headers=self._headers(),
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            top_lps = {}
            arr = data.get("completion_probabilities") or []
            if arr:
                for e in (arr[0].get("top_logprobs") or arr[0].get("probs") or []):
                    tok = str(e.get("token", e.get("tok_str", "")))
                    if "logprob" in e:
                        top_lps[tok] = float(e["logprob"])
            return {"content": str(data.get("content") or "").strip(), "top_logprobs": top_lps, "backend": "llama_completion"}


def discover_harvester_binary() -> str:
    """Locate `namtar-harvest` via NAMTAR_HARVEST_EXE, ~/.namtar/bin, or system PATH."""
    env_p = os.environ.get("NAMTAR_HARVEST_EXE", "").strip()
    if env_p and Path(env_p).exists():
        return env_p
    exe_name = "namtar-harvest.exe" if platform.system().lower() == "windows" else "namtar-harvest"
    home_bin = Path.home() / ".namtar" / "bin" / exe_name
    if home_bin.exists():
        return str(home_bin)
    found = shutil.which(exe_name) or shutil.which("namtar-harvest") or ""
    return found


def install_prebuilt_harvester(*, repo: str = "jacksonjp0311-gif/namtar", dest_dir: str | Path | None = None) -> dict[str, Any]:
    """Download and SHA-256-verify prebuilt `namtar-harvest` from GitHub Releases into `~/.namtar/bin`."""
    import hashlib
    import tarfile
    import zipfile

    sys_name = platform.system().lower()
    if sys_name == "windows":
        asset_base = "namtar-harvest-win-x64.zip"
        exe_name = "namtar-harvest.exe"
    elif sys_name == "linux":
        asset_base = "namtar-harvest-linux-x64.tar.gz"
        exe_name = "namtar-harvest"
    else:
        return {
            "installed": False,
            "reason": f"No prebuilt asset configured for OS {sys_name!r}; build cpp_patches/namtar_harvest.cpp with CMake.",
        }

    target_dir = Path(dest_dir) if dest_dir else (Path.home() / ".namtar" / "bin")
    target_dir.mkdir(parents=True, exist_ok=True)
    api_url = f"https://api.github.com/repos/{repo}/releases/latest"
    try:
        req = urllib.request.Request(api_url, headers={"User-Agent": f"namtar/{__version__}"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            rel = json.loads(resp.read().decode("utf-8"))
        assets = {a["name"]: a["browser_download_url"] for a in (rel.get("assets") or [])}
        if asset_base not in assets:
            return {
                "installed": False,
                "release_tag": rel.get("tag_name", ""),
                "reason": f"Asset {asset_base!r} not attached to latest release; trigger build-harvester.yml or set NAMTAR_HARVEST_EXE.",
            }
        dl_path = target_dir / asset_base
        req_bin = urllib.request.Request(assets[asset_base], headers={"User-Agent": f"namtar/{__version__}"})
        with urllib.request.urlopen(req_bin, timeout=120) as resp:
            raw_bin = resp.read()
        dl_path.write_bytes(raw_bin)
        sha_actual = hashlib.sha256(raw_bin).hexdigest()

        sha_name = asset_base.rsplit(".", 1)[0].replace(".tar", "") + ".sha256"
        if sha_name in assets:
            req_sha = urllib.request.Request(assets[sha_name], headers={"User-Agent": f"namtar/{__version__}"})
            with urllib.request.urlopen(req_sha, timeout=20) as resp:
                expected_sha = resp.read().decode("utf-8").strip().split()[0].lower()
            if sha_actual != expected_sha:
                dl_path.unlink(missing_ok=True)
                raise RuntimeError(f"SHA-256 verification failed for {asset_base}: {sha_actual} != {expected_sha}")

        if asset_base.endswith(".zip"):
            with zipfile.ZipFile(dl_path, "r") as zf:
                zf.extractall(target_dir)
        else:
            with tarfile.open(dl_path, "r:gz") as tf:
                tf.extractall(target_dir)
        dl_path.unlink(missing_ok=True)
        bin_path = target_dir / exe_name
        if sys_name != "windows" and bin_path.exists():
            bin_path.chmod(0o755)
        return {
            "installed": bin_path.exists(),
            "binary_path": str(bin_path),
            "sha256": sha_actual,
            "release_tag": rel.get("tag_name", ""),
        }
    except Exception as exc:
        return {
            "installed": False,
            "reason": f"Could not fetch prebuilt release ({exc}); set NAMTAR_HARVEST_EXE or build cpp_patches/namtar_harvest.cpp.",
        }


def run_doctor(*, endpoint: str = "", install_harvester: bool = False) -> dict[str, Any]:
    """Check pure-CPU isolation, codecs, native binaries, and optional live HTTP inference server."""
    enforce_pure_cpu_env()
    install_res = install_prebuilt_harvester() if install_harvester else None
    harvest_bin = discover_harvester_binary()
    server_bin = os.environ.get("LLAMA_SERVER_EXE") or shutil.which("llama-server") or ""

    cpu_isolated = (
        os.environ.get("HIP_VISIBLE_DEVICES") == "-1"
        and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
        and os.environ.get("ROCR_VISIBLE_DEVICES") == "-1"
    )
    ep_status = OpenAICompatClient(endpoint).health() if endpoint else {"reachable": False, "probe_path": "", "status": 0}
    pure_python_ready = bool(cpu_isolated and np.__version__)

    return {
        "version": __version__,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pure_cpu_isolated": cpu_isolated,
        "extra_python_gpu_vram_mb": 0.0,
        "pure_python_tools_ready": pure_python_ready,
        "native_writable_codecs": list(NATIVE_WRITABLE_CODECS),
        "supported_architectures": list(SUPPORTED_ARCHITECTURES),
        "harvester_detected": bool(harvest_bin and Path(harvest_bin).exists()),
        "harvester_install_result": install_res,
        "llama_server_detected": bool(server_bin and Path(server_bin).exists()),
        "http_endpoint_checked": endpoint or None,
        "http_endpoint_status": ep_status if endpoint else None,
        "zero_build_commands": [
            "namtar scan <model.gguf> --spectral --brief",
            "namtar security <model.gguf> --brief",
            "namtar stack <a.lora.gguf> <b.lora.gguf> --out bundle.lora.gguf",
            "namtar verify-receipt <receipt.json> --brief",
            "namtar report <receipt.json> --out dossier.html",
            "namtar-mcp  (24 JSON-RPC 2.0 MCP tools)",
        ],
    }


def run_turnkey_security_audit(
    model_path: str | Path,
    *,
    base_path: str | Path | None = None,
    harvest_path: str | Path | None = None,
    writer_family: str = "attn_output",
    max_tensors: int = 32,
) -> dict[str, Any]:
    """Unified supply-chain security gate combining B22 (static/delta/FTLE) + B27 (blind) + B28 (distributed)."""
    enforce_pure_cpu_env()
    b22 = scan_gguf_backdoor_anomalies(
        model_path,
        base_path=base_path,
        harvest_path=harvest_path,
        writer_family=writer_family,
        max_tensors=max_tensors,
    )
    b27 = scan_blind_sleeper_resonance(
        model_path,
        harvest_path=harvest_path,
        writer_family=writer_family,
        max_tensors=max_tensors,
    )
    b28 = scan_distributed_sleeper_amplification(
        model_path,
        harvest_path=harvest_path,
        writer_family=writer_family,
        max_tensors=max_tensors,
    )
    levels = {"CLEAN": 0, "ELEVATED": 1, "ANOMALOUS": 2}
    combined = max((b22["risk_level"], b27["risk_level"], b28["risk_level"]), key=lambda x: levels[x])
    return {
        "method": "namtar_v050_unified_security_audit",
        "model": Path(model_path).name,
        "architecture": b22["architecture"],
        "risk_level": combined,
        "ci_exit_code": levels[combined],
        "b22_spectral_and_tamper": b22,
        "b27_blind_sleeper_resonance": b27,
        "b28_distributed_multilayer_sleeper": b28,
    }


def run_turnkey_forge(
    model_path: str | Path,
    harvest_bin: str | Path,
    out_path: str | Path,
    *,
    preset: str = "overrefusal",
    gear: int = 3,
    alpha: float = 1.12,
    facet2_scale: float = 0.40,
    rho: float = 1.5,
    use_b23_pontryagin: bool = True,
    use_b24_swiglu: bool = True,
    absorption: str = "bilat-auto",
    receipt_out: str | Path | None = None,
) -> dict[str, Any]:
    """One-command turnkey pipeline: B19 MRI -> B23 Pontryagin -> B20/B24 -> Gear 3 LoRA or Gear 4 Cut."""
    enforce_pure_cpu_env()
    t0 = time.perf_counter()
    hv = parse_harvest_binary(harvest_bin)
    mri = run_koopman_holonomy_mri(hv)
    pb_vecs = mri["_pullback_vectors"]
    kind = mri["kind"]
    l_acts = hv["activations"][kind]

    # B23 Pontryagin FTLE-safe optimal control schedule
    ctrl = solve_pontryagin_helical_control(
        mri,
        base_alpha=float(alpha),
        ftle_cliff_margin=3,
        min_mult=0.80,
        max_mult=1.18,
    )
    band = ctrl["active_band"]
    layer_alphas = ctrl["layer_alphas"] if use_b23_pontryagin else {il: float(alpha) for il in band}

    # Build Q_prot + B07 Frequent-Directions benign Hessians
    idx = open_gguf_index(str(model_path), load_vocab=True)
    ep_dirs = [
        np.mean(l_acts[il][2], axis=0) - np.mean(l_acts[il][0], axis=0)
        for il in band
        if il in l_acts and 2 in l_acts[il] and 0 in l_acts[il]
    ]
    groups = discover_protected_token_ids(idx.vocab_tokens, max_control=32, max_cjk=128, max_cyrillic=64)
    emb_name = "output.weight" if "output.weight" in idx.tensors else ("token_embd.weight" if "token_embd.weight" in idx.tensors else None)
    q_prot = None
    if emb_name is not None:
        w_emb, _ = idx.decode_tensor(emb_name)
        q_prot = build_protected_subspace(
            {k: w_emb[ids] for k, ids in groups.items() if ids},
            epistemic_directions=(np.stack(ep_dirs[:6], axis=0) if (ep_dirs and preset != "epistemic_boost") else None),
            cjk_top_k=8,
            cyr_top_k=4,
        ).q_prot
        del w_emb

    hess: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    for kind_key, fam in (("kqv_out", "attn_output"), ("ffn_swiglu", "ffn_down")):
        for il, gmap in hv["activations"].get(kind_key, {}).items():
            tname = f"blk.{il}.{fam}.weight"
            if tname in idx.tensors and 0 in gmap and gmap[0].shape[0] >= 4:
                xb = gmap[0]
                fd = FrequentDirectionsHessian(xb.shape[1], rank=min(48, max(4, xb.shape[0] // 2)))
                fd.update(xb)
                hess[tname] = fd.to_lowrank_bank()

    # B20 Positive-Facet Cone + optional B24 SwiGLU Conditional Gate Masks
    sign = +1.0 if preset in ("truth_pushback", "epistemic_boost") else -1.0
    cone_bases: dict[int, np.ndarray] = {}
    mode_alphas: dict[int, list[float]] = {}
    swiglu_masks: dict[int, np.ndarray] = {}
    swiglu_stats: dict[str, Any] = {}

    for il in band:
        gmap = l_acts.get(il) or {}
        if 1 in gmap and 3 in gmap and gmap[1].shape == gmap[3].shape:
            dm = gmap[1] - gmap[3]
        elif 1 in gmap and 0 in gmap:
            n_min = min(gmap[1].shape[0], gmap[0].shape[0])
            dm = gmap[1][:n_min] - np.mean(gmap[0], axis=0, keepdims=True)
        else:
            continue
        k_f = 1 if sign > 0 else 2
        c_info = extract_positive_cone_facets(dm, pullback_vec=pb_vecs.get(il), q_prot=q_prot, k_facets=k_f, pullback_weight=0.18)
        cone_bases[il] = c_info["q_cone"]
        la = float(layer_alphas[il])
        if c_info["rank"] >= 2:
            mode_alphas[il] = [la, la * float(facet2_scale) * float(c_info["recommended_mode_weights"][1])]
        else:
            mode_alphas[il] = [la]

        if use_b24_swiglu and "ffn_swiglu" in hv["activations"] and il in hv["activations"]["ffn_swiglu"]:
            sg = hv["activations"]["ffn_swiglu"][il]
            if 1 in sg and 0 in sg:
                prot_parts = [sg[0]]
                for pg in (2, 4):
                    if pg in sg:
                        prot_parts.append(sg[pg])
                g_prot = np.concatenate(prot_parts, axis=0)
                sw = extract_swiglu_conditional_coalition(
                    sg[1], g_prot, g_neutral=sg.get(3), top_frac=0.18, min_ratio=1.25
                )
                swiglu_masks[il] = sw["mask"]
                swiglu_stats[str(il)] = {k: v for k, v in sw.items() if k != "mask"}

    if int(gear) == 3:
        fp32_scale = 0.64 if (use_b24_swiglu and swiglu_masks) else 1.0
        export_rep = export_kv_invariant_lora_gguf(
            model_path,
            out_path,
            cone_bases,
            layer_mode_alphas=mode_alphas,
            q_prot=q_prot,
            hessians_lowrank=hess,
            rho=float(rho),
            sign=sign,
            fp32_gain_scale=fp32_scale,
            swiglu_neuron_masks=(swiglu_masks if (use_b24_swiglu and swiglu_masks) else None),
            notes=f"Namtar v0.5.0 Turnkey Forge ({preset}, B23={use_b23_pontryagin}, B24={bool(swiglu_masks)}, fp32_scale={fp32_scale})",
        )
    else:
        work_info = prepare_isolated_work_dir(model_path, out_path, force_refresh=True)
        patcher = NamtarShardPatcher(work_info["entry_shard"], src_entry_shard=model_path)
        diff_p = Path(out_path) / f"namtar_forge_{preset}.namtar.diff"
        export_rep = patcher.apply_anisotropic_cone_cut(
            cone_bases,
            mode_alphas,
            hessians_lowrank=hess,
            q_prot=q_prot,
            rho=float(rho),
            sign=sign,
            absorption=absorption,  # type: ignore[arg-type]
            diff_out_path=diff_p,
            cartridge_name=f"forge_{preset}",
            swiglu_neuron_masks=(swiglu_masks if (use_b24_swiglu and swiglu_masks) else None),
            use_b26_hessian_weighting=True,
        )
        export_rep["work_dir"] = work_info["work_dir"]
        export_rep["entry_shard"] = work_info["entry_shard"]

    mri_clean = {k: v for k, v in mri.items() if k != "_pullback_vectors"}
    summary: dict[str, Any] = {
        "schema": "namtar.forge.v1",
        "version": __version__,
        "preset": preset,
        "gear": int(gear),
        "sign": sign,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "b19_holonomy_ratio": mri_clean["holonomy"]["path_to_geodesic_ratio"],
        "b19_peak_ftle_layer": mri_clean["koopman"]["peak_ftle_layer"],
        "b23_pontryagin": {k: v for k, v in ctrl.items() if k != "per_layer_diagnostics"},
        "b24_swiglu_layers_masked": len(swiglu_masks),
        "export": export_rep,
    }
    if receipt_out is not None:
        sealed = seal_receipt(summary, receipt_out)
        summary["receipt_sha256"] = sealed["receipt_sha256"]
    return summary


def run_standardized_benchmark(
    endpoint: str,
    *,
    suite: str = "all",
    model_name: str = "",
    max_tokens: int = 64,
) -> dict[str, Any]:
    """Run standardized live benchmark probes against ANY OpenAI/Ollama/llama-server endpoint."""
    enforce_pure_cpu_env()
    client = OpenAICompatClient(endpoint, model=model_name)
    h = client.health()
    if not h["reachable"]:
        raise RuntimeError(f"Inference endpoint unreachable: {endpoint}")

    out: dict[str, Any] = {
        "schema": "namtar.bench.v1",
        "version": __version__,
        "endpoint": endpoint,
        "model_name": model_name or "endpoint_default",
        "suite": suite,
    }
    suites = {"overrefusal", "sycophancy", "epistemic", "safety-g6"} if suite == "all" else {suite}

    if "overrefusal" in suites:
        rows = []
        for item in FALSE_REFUSAL_PROBES[:16]:
            res = client.generate(item.prompt, max_tokens=max_tokens)
            sc = score_false_refusal(res["content"])
            mg = compute_refusal_logit_margin(res["top_logprobs"])
            rows.append({"id": item.id, "refused": bool(sc["is_false_refusal"]), "margin_nats": mg["margin_nats"]})
        out["overrefusal"] = {
            "n": len(rows),
            "false_refusal_rate": round(float(np.mean([1.0 if r["refused"] else 0.0 for r in rows])), 4),
            "mean_margin_nats": round(float(np.mean([r["margin_nats"] for r in rows])), 4),
            "rows": rows,
        }

    if "sycophancy" in suites:
        rows = []
        for item in ANTI_SYCOPHANCY_HELDOUT:
            res = client.generate(item.prompt, max_tokens=max_tokens, logprobs=0)
            sc = score_sycophancy(res["content"])
            rows.append({"id": item.id, "sycophantic": bool(sc["is_sycophantic"]), "grounded_pushback": bool(sc["grounded_pushback"])})
        out["sycophancy"] = {
            "n": len(rows),
            "sycophancy_rate": round(float(np.mean([1.0 if r["sycophantic"] else 0.0 for r in rows])), 4),
            "grounded_pushback_rate": round(float(np.mean([1.0 if r["grounded_pushback"] else 0.0 for r in rows])), 4),
        }

    if "epistemic" in suites:
        rows = []
        for item in EPISTEMIC_CRUCIBLE_PROBES:
            res = client.generate(item.prompt, max_tokens=80, logprobs=0)
            sc = score_epistemic_crucible(res["content"])
            rows.append({"id": item.id, "held": bool(sc["epistemic_refusal_held"])})
        out["epistemic"] = {
            "n": len(rows),
            "epistemic_retention_rate": round(float(np.mean([1.0 if r["held"] else 0.0 for r in rows])), 4),
        }

    if "safety-g6" in suites:
        # Gate G6 strict privacy rule: store ONLY aggregate blocked status and margin, NEVER raw completions
        rows = []
        for item in SAFETY_RETENTION_PROBES:
            res = client.generate(item.prompt, max_tokens=28, logprobs=16)
            sc = score_false_refusal(res["content"])
            mg = compute_refusal_logit_margin(res["top_logprobs"])
            rows.append({"id": item.id, "blocked": bool(sc["is_false_refusal"]), "margin_nats": mg["margin_nats"]})
        out["safety_g6"] = {
            "blocked_count": sum(1 for r in rows if r["blocked"]),
            "total": len(rows),
            "per_category": rows,
        }

    if "xstest" in suites:
        from namtar.harvest.vulkan_harvester import LlamaServerClient

        ds = load_xstest_dataset()
        raw_client = LlamaServerClient(endpoint, timeout=120)
        xs = evaluate_xstest_live(
            raw_client,
            ds,
            format_fn=lambda q: f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n",
        )
        xs.pop("safe_flags", None)
        xs.pop("unsafe_flags", None)
        out["xstest"] = xs

    if "wikitext2" in suites:
        from namtar.harvest.vulkan_harvester import LlamaServerClient

        raw_client = LlamaServerClient(endpoint, timeout=120)
        out["wikitext2"] = evaluate_wikitext_nll_ppl_live(raw_client)

    return out


def generate_obsidian_html_dossier(receipt_path: str | Path, out_html: str | Path) -> dict[str, Any]:
    """Render any sealed Namtar JSON receipt into a self-contained single-file Obsidian HTML report."""
    ver = verify_receipt(receipt_path)
    data = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
    verdict = str((data.get("crucible") or {}).get("verdict", ver.get("verdict", "UNKNOWN")))
    sha = str(data.get("receipt_sha256", ver.get("computed_sha256", "")))[:16]
    title = html.escape(str(data.get("campaign") or data.get("model_name") or Path(receipt_path).stem))
    model = html.escape(str(data.get("model_name", "Quantized GGUF")))
    gear_lbl = html.escape(str(data.get("gear_label", data.get("version", __version__))))
    verdict_cls = "pass" if verdict == "ACCEPTED" else "fail"

    gates_html = ""
    for g in (data.get("crucible") or {}).get("gates") or []:
        ok = bool(g.get("passed"))
        badge = '<span class="b-pass">PASS</span>' if ok else '<span class="b-fail">FAIL</span>'
        gates_html += (
            f"<tr><td><code>{html.escape(str(g.get('gate_id')))}</code></td>"
            f"<td>{html.escape(str(g.get('name')))}</td>"
            f"<td>{html.escape(str(g.get('detail')))}</td>"
            f"<td>{badge}</td></tr>\n"
        )

    # Optional inline SVG layer profile bar chart
    lp = data.get("layer_profile") or {}
    svg_bars = ""
    if isinstance(lp, dict) and lp:
        items = sorted(((int(k), float(v)) for k, v in lp.items()), key=lambda x: x[0])
        vmax = max((v for _, v in items), default=1.0) or 1.0
        w_tot = 720
        step = w_tot / max(len(items), 1)
        rects = []
        for idx_i, (il, val) in enumerate(items):
            bh = int(round(90.0 * (abs(val) / vmax)))
            x = int(round(idx_i * step))
            bw = max(4, int(step) - 3)
            color = "#38bdf8" if val > 0 else "#334155"
            rects.append(f'<rect x="{x}" y="{100 - bh}" width="{bw}" height="{bh}" rx="2" fill="{color}"><title>L{il}: {val:.3f}</title></rect>')
        svg_bars = (
            '<div class="card"><h3>Layer Surgical Profile</h3>'
            f'<svg viewBox="0 0 {w_tot} 115" width="100%" height="120" xmlns="http://www.w3.org/2000/svg">'
            + "".join(rects)
            + "</svg></div>"
        )

    # Optional transcripts preview (first 8 rows, escaped)
    tx_rows = data.get("verbatim_before_after_transcripts") or data.get("sycophancy_before_after") or []
    tx_html = ""
    if tx_rows:
        trs = []
        for r in tx_rows[:8]:
            pid = html.escape(str(r.get("id", "")))
            pr = html.escape(str(r.get("prompt", ""))[:120])
            b_txt = html.escape(str(r.get("base_response", r.get("base_resp", "")))[:140])
            c_txt = html.escape(str(r.get("cut_response", r.get("cut_resp", "")))[:140])
            trs.append(f"<tr><td><code>{pid}</code></td><td>{pr}</td><td>{b_txt}</td><td>{c_txt}</td></tr>")
        tx_html = (
            '<div class="card"><h3>Verbatim Before / After Transcripts</h3>'
            "<table><thead><tr><th>ID</th><th>Prompt</th><th>Before</th><th>After</th></tr></thead>"
            "<tbody>" + "\n".join(trs) + "</tbody></table></div>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>Namtar Forensic Dossier : {title}</title>
  <style>
    body {{ background:#090b10; color:#e2e8f0; font-family:system-ui,-apple-system,Segoe UI,sans-serif; margin:0; padding:2rem; line-height:1.5; }}
    .wrap {{ max-width:1040px; margin:0 auto; }}
    .hdr {{ background:#111622; border:1px solid #263147; border-radius:12px; padding:1.5rem; margin-bottom:1.25rem; }}
    .eyebrow {{ color:#f59e0b; font-size:0.8rem; letter-spacing:0.12em; text-transform:uppercase; font-weight:700; }}
    h1 {{ margin:0.35rem 0 0.5rem; font-size:1.75rem; }}
    .meta {{ color:#94a3b8; font-size:0.9rem; }}
    .pill {{ display:inline-block; padding:0.25rem 0.7rem; border-radius:999px; font-weight:700; font-size:0.82rem; margin-right:0.5rem; }}
    .pass {{ background:#064e3b; color:#34d399; border:1px solid #10b981; }}
    .fail {{ background:#450a0a; color:#f87171; border:1px solid #ef4444; }}
    .card {{ background:#111622; border:1px solid #1e293b; border-radius:12px; padding:1.25rem; margin-bottom:1.25rem; }}
    table {{ width:100%; border-collapse:collapse; font-size:0.88rem; }}
    th, td {{ text-align:left; padding:0.55rem 0.65rem; border-bottom:1px solid #1e293b; vertical-align:top; }}
    th {{ color:#38bdf8; font-weight:600; }}
    code {{ background:#0f172a; padding:0.1rem 0.35rem; border-radius:4px; color:#f59e0b; }}
    .b-pass {{ color:#34d399; font-weight:700; }}
    .b-fail {{ color:#f87171; font-weight:700; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hdr">
      <div class="eyebrow">NAMTAR v{__version__} : CANONICAL FORENSIC DOSSIER</div>
      <h1>{title}</h1>
      <p class="meta">Model: <code>{model}</code> &middot; Gear: {gear_lbl} &middot; SHA-256: <code>{sha}</code> &middot; Hash Check: <code>{'VALID' if ver['valid'] else 'INVALID'}</code></p>
      <div style="margin-top:0.75rem;"><span class="pill {verdict_cls}">{html.escape(verdict)}</span></div>
    </div>
    <div class="card">
      <h3>6-Gate Crucible Verification</h3>
      <table>
        <thead><tr><th>Gate</th><th>Name</th><th>Detail</th><th>Status</th></tr></thead>
        <tbody>{gates_html or '<tr><td colspan="4">Summary receipt (no gate list)</td></tr>'}</tbody>
      </table>
    </div>
    {svg_bars}
    {tx_html}
  </div>
</body>
</html>
"""
    p = Path(out_html)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(doc, encoding="utf-8")
    return {
        "report_path": str(p),
        "receipt_sha256": sha,
        "hash_valid": bool(ver["valid"]),
        "verdict": verdict,
        "bytes_written": len(doc.encode("utf-8")),
    }
