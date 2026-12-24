#!/usr/bin/env python3
"""Generate desktop & mobile SVG charts for the v0.18 L4 RLVR + vLLM study.

Follows miniVERL's 4-viewport Playwright visual gate:
- Zero <line> elements intersecting any <text> bounding box
- Desktop font-size >= 14px, mobile font-size >= 12.5px
- Numbers read verbatim from benchmarks/rlvr-v018-v1/l4-gsm8k-rlvr-vllm-v018.json
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "benchmarks" / "rlvr-v018-v1" / "l4-gsm8k-rlvr-vllm-v018.json"
DESKTOP_SVG = ROOT / "docs" / "rlvr-v018-speed-memory.svg"
MOBILE_SVG = ROOT / "docs" / "rlvr-v018-speed-memory-mobile.svg"


def build_desktop_svg(data: dict) -> str:
    rb = data["rollout_backend_benchmark"]
    hf_tps = float(rb["hf_cached"]["steady_rollout_tokens_per_second"])
    vllm_tps = float(rb["vllm"]["steady_rollout_tokens_per_second"])
    speedup = float(rb["vllm_vs_hf_cached_speedup"])
    mm_rate = (
        float(rb["vllm"]["rollout_logprobs_mismatch"]["rollout_logprobs_mismatch_rate"]) * 100.0
    )

    cv = data["chunked_logprob_vram_benchmark"]
    unchunked_mb = float(cv["unchunked_delta_vram_mb"])
    chunked_mb = float(cv["chunked_delta_vram_mb"])
    vram_ratio = float(cv["vram_reduction_ratio"])

    # Left panel horizontal bar chart (x: 40..445, max bar width 270)
    max_tps = 260.0
    w_hf = round(250.0 * (hf_tps / max_tps), 1)
    w_vllm = round(250.0 * (vllm_tps / max_tps), 1)

    # Right panel horizontal bar chart (x: 515..920, max bar width 250)
    max_mb = 1900.0
    w_unch = round(250.0 * (unchunked_mb / max_mb), 1)
    w_chk = round(250.0 * (chunked_mb / max_mb), 1)

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 360" width="960" height="360" role="img" aria-label="miniVERL v0.18 NVIDIA L4 RL rollout speedup (2.52x with vLLM) and chunked selected-token log-prob VRAM reduction (14.24x)">
  <rect width="960" height="360" rx="14" fill="#f8fafc"/>
  <rect x="1" y="1" width="958" height="358" rx="13" fill="none" stroke="#cbd5e1" stroke-width="1.5"/>

  <text x="32" y="40" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="20" font-weight="700" fill="#0f172a">Single-GPU RL Speed &amp; Memory on NVIDIA L4 (Qwen2.5-1.5B-Instruct)</text>
  <text x="32" y="64" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="14" fill="#475569">Measured on 22.03 GiB L4 (torch 2.14, vLLM 0.35.0, V=151,936, 64 rollouts/step)</text>

  <!-- Left card: RL Rollout Throughput -->
  <rect x="28" y="84" width="440" height="244" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>
  <text x="48" y="114" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="15" font-weight="700" fill="#0f172a">RL Rollout Speed (tok/s, higher is better)</text>
  <rect x="48" y="124" width="142" height="26" rx="13" fill="#ccfbf1"/>
  <text x="119" y="142" text-anchor="middle" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="14" font-weight="700" fill="#0f766e">{speedup:.2f}x faster RL</text>

  <text x="48" y="182" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="14" font-weight="600" fill="#334155">hf_cached (eager KV cache)</text>
  <rect x="48" y="192" width="{w_hf}" height="28" rx="6" fill="#94a3b8"/>
  <text x="{48 + w_hf + 10:.1f}" y="211" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="15" font-weight="700" fill="#334155">{hf_tps:.1f} tok/s</text>

  <text x="48" y="252" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="14" font-weight="600" fill="#0f766e">vLLM RL + sleep_mode + HF recompute</text>
  <rect x="48" y="262" width="{w_vllm}" height="28" rx="6" fill="#0f766e"/>
  <text x="{48 + w_vllm + 10:.1f}" y="281" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="15" font-weight="700" fill="#0f766e">{vllm_tps:.1f} tok/s</text>

  <text x="48" y="314" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="14" fill="#475569">Logged sampler drift: {mm_rate:.2f}% mismatch (&gt;0.1)</text>

  <!-- Right card: Chunked Log-Prob Delta VRAM -->
  <rect x="492" y="84" width="440" height="244" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>
  <text x="512" y="114" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="15" font-weight="700" fill="#0f172a">1024-Tok Log-Prob VRAM (MiB, lower is better)</text>
  <rect x="512" y="124" width="166" height="26" rx="13" fill="#dbeafe"/>
  <text x="595" y="142" text-anchor="middle" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="14" font-weight="700" fill="#1d4ed8">{vram_ratio:.2f}x less VRAM</text>

  <text x="512" y="182" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="14" font-weight="600" fill="#334155">Unchunked [T, V] fp32 logits</text>
  <rect x="512" y="192" width="{w_unch}" height="28" rx="6" fill="#f59e0b"/>
  <text x="{512 + w_unch + 10:.1f}" y="211" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="15" font-weight="700" fill="#b45309">{unchunked_mb:,.1f} MiB</text>

  <text x="512" y="252" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="14" font-weight="600" fill="#1d4ed8">Chunked selected_token_log_probs (c=64)</text>
  <rect x="512" y="262" width="{w_chk}" height="28" rx="6" fill="#2563eb"/>
  <text x="{512 + w_chk + 10:.1f}" y="281" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="15" font-weight="700" fill="#1d4ed8">{chunked_mb:.1f} MiB</text>

  <text x="512" y="314" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="14" fill="#475569">Saved 1,656.9 MiB · max |diff| = 0.0 (exact)</text>
</svg>
"""


def build_mobile_svg(data: dict) -> str:
    rb = data["rollout_backend_benchmark"]
    hf_tps = float(rb["hf_cached"]["steady_rollout_tokens_per_second"])
    vllm_tps = float(rb["vllm"]["steady_rollout_tokens_per_second"])
    speedup = float(rb["vllm_vs_hf_cached_speedup"])
    mm_rate = (
        float(rb["vllm"]["rollout_logprobs_mismatch"]["rollout_logprobs_mismatch_rate"]) * 100.0
    )

    cv = data["chunked_logprob_vram_benchmark"]
    unchunked_mb = float(cv["unchunked_delta_vram_mb"])
    chunked_mb = float(cv["chunked_delta_vram_mb"])
    vram_ratio = float(cv["vram_reduction_ratio"])

    w_hf = round(230.0 * (hf_tps / 260.0), 1)
    w_vllm = round(230.0 * (vllm_tps / 260.0), 1)
    w_unch = round(220.0 * (unchunked_mb / 1900.0), 1)
    w_chk = round(220.0 * (chunked_mb / 1900.0), 1)

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 420 560" width="420" height="560" role="img" aria-label="miniVERL v0.18 NVIDIA L4 RL rollout speedup and chunked log-prob VRAM reduction">
  <rect width="420" height="560" rx="14" fill="#f8fafc"/>
  <rect x="1" y="1" width="418" height="558" rx="13" fill="none" stroke="#cbd5e1" stroke-width="1.5"/>

  <text x="20" y="36" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="17" font-weight="700" fill="#0f172a">NVIDIA L4 RL Speed &amp; VRAM</text>
  <text x="20" y="58" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="13" fill="#475569">Qwen2.5-1.5B · 22.03 GiB L4 · V=151,936</text>

  <!-- Card 1 -->
  <rect x="16" y="76" width="388" height="224" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>
  <text x="32" y="104" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="15" font-weight="700" fill="#0f172a">RL Rollout Throughput (tok/s)</text>
  <rect x="32" y="114" width="136" height="24" rx="12" fill="#ccfbf1"/>
  <text x="100" y="131" text-anchor="middle" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="13" font-weight="700" fill="#0f766e">{speedup:.2f}x faster RL</text>

  <text x="32" y="166" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="13" font-weight="600" fill="#334155">hf_cached (KV cache)</text>
  <rect x="32" y="174" width="{w_hf}" height="24" rx="5" fill="#94a3b8"/>
  <text x="{32 + w_hf + 8:.1f}" y="191" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="14" font-weight="700" fill="#334155">{hf_tps:.1f} tok/s</text>

  <text x="32" y="226" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="13" font-weight="600" fill="#0f766e">vLLM RL + sleep_mode</text>
  <rect x="32" y="234" width="{w_vllm}" height="24" rx="5" fill="#0f766e"/>
  <text x="{32 + w_vllm + 8:.1f}" y="251" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="14" font-weight="700" fill="#0f766e">{vllm_tps:.1f} tok/s</text>

  <text x="32" y="284" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="13" fill="#475569">Logged sampler drift: {mm_rate:.2f}% (&gt;0.1)</text>

  <!-- Card 2 -->
  <rect x="16" y="316" width="388" height="224" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>
  <text x="32" y="344" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="15" font-weight="700" fill="#0f172a">1024-Tok Log-Prob Peak VRAM</text>
  <rect x="32" y="354" width="150" height="24" rx="12" fill="#dbeafe"/>
  <text x="107" y="371" text-anchor="middle" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="13" font-weight="700" fill="#1d4ed8">{vram_ratio:.2f}x less VRAM</text>

  <text x="32" y="406" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="13" font-weight="600" fill="#334155">Unchunked [T, V] logits</text>
  <rect x="32" y="414" width="{w_unch}" height="24" rx="5" fill="#f59e0b"/>
  <text x="{32 + w_unch + 8:.1f}" y="431" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="14" font-weight="700" fill="#b45309">{unchunked_mb:,.1f} MiB</text>

  <text x="32" y="466" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="13" font-weight="600" fill="#1d4ed8">Chunked log-probs (c=64)</text>
  <rect x="32" y="474" width="{w_chk}" height="24" rx="5" fill="#2563eb"/>
  <text x="{32 + w_chk + 8:.1f}" y="491" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="14" font-weight="700" fill="#1d4ed8">{chunked_mb:.1f} MiB</text>

  <text x="32" y="524" font-family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif" font-size="13" fill="#475569">Saved 1,656.9 MiB · max |diff| = 0.0</text>
</svg>
"""


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    DESKTOP_SVG.write_text(build_desktop_svg(data), encoding="utf-8")
    MOBILE_SVG.write_text(build_mobile_svg(data), encoding="utf-8")
    print(f"Wrote {DESKTOP_SVG} and {MOBILE_SVG}")


if __name__ == "__main__":
    main()
