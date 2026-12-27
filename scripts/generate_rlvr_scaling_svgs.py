#!/usr/bin/env python3
"""Generate responsive desktop and mobile SVGs for the Blackwell Countdown RLVR scaling study."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "benchmarks" / "rlvr-scaling-v1" / "blackwell-countdown-rlvr-v1.json"
DESKTOP_OUT = ROOT / "docs" / "rlvr-scaling-curves.svg"
MOBILE_OUT = ROOT / "docs" / "rlvr-scaling-curves-mobile.svg"

FONT = "system-ui, -apple-system, Segoe UI, Roboto, sans-serif"

ARM_STYLES = [
    ("dapo_gspo", "DAPO+GSPO", "#0f766e", 3.2),
    ("dr_grpo", "Dr.GRPO", "#d97706", 2.6),
    ("grpo", "GRPO", "#2563eb", 2.6),
]


def _build_desktop_svg(data: dict) -> str:
    arms = data["arms"]
    w, h = 880, 464
    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        'role="img" aria-label="Single-GPU Countdown RLVR scaling on Qwen2.5-3B-Instruct: held-out greedy Pass@1 rises from 15.0% baseline to 38.5% with DAPO+GSPO (+23.5 pp), 34.5% with Dr.GRPO (+19.5 pp), and 33.5% with GRPO (+18.5 pp, 42.5% peak at step 60) in 10.7 to 11.2 GiB peak VRAM.">',
        f'  <rect width="{w}" height="{h}" rx="14" fill="#f8fafc"/>',
        f'  <rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="13" fill="none" stroke="#cbd5e1" stroke-width="1.5"/>',
        f'  <text x="24" y="38" font-family="{FONT}" font-size="19" font-weight="700" fill="#0f172a">Single-GPU Countdown RLVR Scaling (Qwen2.5-3B-Instruct, 120 Steps)</text>',
        f'  <text x="24" y="62" font-family="{FONT}" font-size="14" fill="#475569">Blackwell 96 GB · 23,040 rollouts (3 arms × 7,680) · 200 held-out Pass@1 · 10.7–11.2 GiB VRAM</text>',
    ]

    # --- Left Card: Learning Curve ---
    lines.append(
        '  <rect x="24" y="80" width="408" height="360" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>'
    )
    lines.append(
        f'  <text x="40" y="108" font-family="{FONT}" font-size="15" font-weight="700" fill="#0f172a">Held-Out Pass@1 Curves (n=200)</text>'
    )
    lines.append('  <g data-role="legend">')
    leg_x = [40, 174, 286]
    for (arm_key, label, color, _), lx in zip(ARM_STYLES, leg_x, strict=True):
        del arm_key
        lines.append(f'    <rect x="{lx}" y="122" width="14" height="5" rx="2.5" fill="{color}"/>')
        lines.append(
            f'    <text x="{lx + 20}" y="130" font-family="{FONT}" font-size="14" font-weight="600" fill="#334155">{label}</text>'
        )
    lines.append("  </g>")

    px0, py0, pw, ph = 86.0, 366.0, 322.0, 208.0
    max_y = 45.0
    lines.append('  <g data-role="plot-region">')
    for ytick in (0, 15, 30, 45):
        yy = py0 - (ytick / max_y) * ph
        dash = ' stroke-dasharray="5 4" stroke="#94a3b8"' if ytick == 15 else ' stroke="#e2e8f0"'
        lines.append(
            f'    <line x1="{px0:.1f}" y1="{yy:.1f}" x2="{px0 + pw:.1f}" y2="{yy:.1f}" stroke-width="1"{dash}/>'
        )
    for xtick in (0, 30, 60, 90, 120):
        xx = px0 + (xtick / 120.0) * pw
        lines.append(
            f'    <line x1="{xx:.1f}" y1="{py0 - ph:.1f}" x2="{xx:.1f}" y2="{py0:.1f}" stroke="#f1f5f9" stroke-width="1"/>'
        )
    lines.append(
        f'    <line x1="{px0:.1f}" y1="{py0:.1f}" x2="{px0 + pw:.1f}" y2="{py0:.1f}" stroke="#64748b" stroke-width="1.5"/>'
    )
    lines.append(
        f'    <line x1="{px0:.1f}" y1="{py0:.1f}" x2="{px0:.1f}" y2="{py0 - ph:.1f}" stroke="#64748b" stroke-width="1.5"/>'
    )
    for arm_key, _label, color, sw in ARM_STYLES:
        hist = arms[arm_key]["eval_history"]
        pts = [
            (
                px0 + (float(row["step"]) / 120.0) * pw,
                py0 - (float(row["exact_match_accuracy"]) * 100.0 / max_y) * ph,
            )
            for row in hist
        ]
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        lines.append(
            f'    <polyline fill="none" stroke="{color}" stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round" points="{poly}"/>'
        )
        for x, y in pts:
            lines.append(
                f'    <circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}" stroke="#ffffff" stroke-width="1.5"/>'
            )
    lines.append("  </g>")

    for ytick in (0, 15, 30, 45):
        yy = py0 - (ytick / max_y) * ph
        lines.append(
            f'  <text x="76" y="{yy + 5:.1f}" text-anchor="end" font-family="{FONT}" font-size="14" fill="#475569">{ytick}%</text>'
        )
    for xtick in (0, 30, 60, 90, 120):
        xx = px0 + (xtick / 120.0) * pw
        lines.append(
            f'  <text x="{xx:.1f}" y="{py0 + 22:.1f}" text-anchor="middle" font-family="{FONT}" font-size="14" fill="#475569">{xtick}</text>'
        )
    lines.append(
        f'  <text x="{px0 + pw / 2:.1f}" y="420" text-anchor="middle" font-family="{FONT}" font-size="14" font-weight="600" fill="#334155">RL Optimizer Steps (64 rollouts / step)</text>'
    )

    # --- Right Card: Final Outcome Comparison ---
    lines.append(
        '  <rect x="448" y="80" width="408" height="360" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>'
    )
    lines.append(
        f'  <text x="466" y="108" font-family="{FONT}" font-size="15" font-weight="700" fill="#0f172a">Final Pass@1, 4-Num &amp; Stability</text>'
    )
    lines.append('  <rect x="466" y="116" width="300" height="30" rx="15" fill="#ccfbf1"/>')
    lines.append(
        f'  <text x="616" y="136" text-anchor="middle" font-family="{FONT}" font-size="14" font-weight="700" fill="#0f766e">DAPO+GSPO: +23.5 pp · 43.7m</text>'
    )

    rows = [
        (
            "Baseline (Step 0)",
            data["baseline_eval"]["exact_match_accuracy"] * 100.0,
            "#94a3b8",
            "15.0% · 4-num 2%",
            "fmt 43.5% · 396 tok",
        ),
        (
            "GRPO (vanilla, clip 0.2)",
            arms["grpo"]["final_em"] * 100.0,
            "#2563eb",
            "33.5% · 4-num 23%",
            "fmt 39.5% · 345 tok · 51.7m",
        ),
        (
            "Dr.GRPO (no std norm)",
            arms["dr_grpo"]["final_em"] * 100.0,
            "#d97706",
            "34.5% · 4-num 20%",
            "fmt 87.5% · 202 tok · 59.3m",
        ),
        (
            "DAPO+GSPO (0.28 + overlong)",
            arms["dapo_gspo"]["final_em"] * 100.0,
            "#0f766e",
            "38.5% · 4-num 24%",
            "fmt 75.0% · 237 tok · 43.7m",
        ),
    ]
    bar_x0 = 466.0
    max_bar_w = 164.0
    for idx, (title, em, color, val_txt, meta_txt) in enumerate(rows):
        y = 168 + idx * 66
        bw = (em / 45.0) * max_bar_w
        lines.append(
            f'  <text x="466" y="{y}" font-family="{FONT}" font-size="14" font-weight="700" fill="#1e293b">{title}</text>'
        )
        lines.append(
            f'  <rect x="{bar_x0:.1f}" y="{y + 8}" width="{bw:.1f}" height="20" rx="5" fill="{color}"/>'
        )
        lines.append(
            f'  <text x="{bar_x0 + bw + 8:.1f}" y="{y + 23}" font-family="{FONT}" font-size="14" font-weight="700" fill="{color if idx > 0 else "#475569"}">{val_txt}</text>'
        )
        lines.append(
            f'  <text x="466" y="{y + 45}" font-family="{FONT}" font-size="14" fill="#64748b">{meta_txt}</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def _build_mobile_svg(data: dict) -> str:
    arms = data["arms"]
    w, h = 360, 670
    lines: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        'role="img" aria-label="Single-GPU Countdown RLVR scaling on Qwen2.5-3B-Instruct (mobile layout): held-out Pass@1 curves and final comparison showing DAPO+GSPO reaching 38.5% (+23.5 pp) in 11.2 GiB VRAM.">',
        f'  <rect width="{w}" height="{h}" rx="12" fill="#f8fafc"/>',
        f'  <rect x="1" y="1" width="{w - 2}" height="{h - 2}" rx="11" fill="none" stroke="#cbd5e1" stroke-width="1.5"/>',
        f'  <text x="16" y="30" font-family="{FONT}" font-size="16" font-weight="700" fill="#0f172a">Countdown RLVR Scaling (3B)</text>',
        f'  <text x="16" y="50" font-family="{FONT}" font-size="12" fill="#475569">23,040 rollouts · n=200 held-out · 11.2 GiB</text>',
    ]

    lines.append(
        '  <rect x="14" y="64" width="332" height="278" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>'
    )
    lines.append(
        f'  <text x="26" y="88" font-family="{FONT}" font-size="14" font-weight="700" fill="#0f172a">Held-Out Pass@1 Curves (Step 0–120)</text>'
    )
    lines.append('  <g data-role="legend">')
    leg_x = [26, 146, 246]
    for (_key, label, color, _), lx in zip(ARM_STYLES, leg_x, strict=True):
        lines.append(f'    <rect x="{lx}" y="102" width="12" height="4" rx="2" fill="{color}"/>')
        lines.append(
            f'    <text x="{lx + 16}" y="108" font-family="{FONT}" font-size="12" font-weight="600" fill="#334155">{label}</text>'
        )
    lines.append("  </g>")

    px0, py0, pw, ph = 64.0, 292.0, 262.0, 162.0
    max_y = 45.0
    lines.append('  <g data-role="plot-region">')
    for ytick in (0, 15, 30, 45):
        yy = py0 - (ytick / max_y) * ph
        dash = ' stroke-dasharray="4 3" stroke="#94a3b8"' if ytick == 15 else ' stroke="#e2e8f0"'
        lines.append(
            f'    <line x1="{px0:.1f}" y1="{yy:.1f}" x2="{px0 + pw:.1f}" y2="{yy:.1f}" stroke-width="1"{dash}/>'
        )
    lines.append(
        f'    <line x1="{px0:.1f}" y1="{py0:.1f}" x2="{px0 + pw:.1f}" y2="{py0:.1f}" stroke="#64748b" stroke-width="1.5"/>'
    )
    lines.append(
        f'    <line x1="{px0:.1f}" y1="{py0:.1f}" x2="{px0:.1f}" y2="{py0 - ph:.1f}" stroke="#64748b" stroke-width="1.5"/>'
    )
    for arm_key, _label, color, sw in ARM_STYLES:
        hist = arms[arm_key]["eval_history"]
        pts = [
            (
                px0 + (float(row["step"]) / 120.0) * pw,
                py0 - (float(row["exact_match_accuracy"]) * 100.0 / max_y) * ph,
            )
            for row in hist
        ]
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        lines.append(
            f'    <polyline fill="none" stroke="{color}" stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round" points="{poly}"/>'
        )
        for x, y in pts:
            lines.append(
                f'    <circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}" stroke="#ffffff" stroke-width="1.2"/>'
            )
    lines.append("  </g>")

    for ytick in (0, 15, 30, 45):
        yy = py0 - (ytick / max_y) * ph
        lines.append(
            f'  <text x="56" y="{yy + 4:.1f}" text-anchor="end" font-family="{FONT}" font-size="12" fill="#475569">{ytick}%</text>'
        )
    for xtick in (0, 30, 60, 90, 120):
        xx = px0 + (xtick / 120.0) * pw
        lines.append(
            f'  <text x="{xx:.1f}" y="{py0 + 18:.1f}" text-anchor="middle" font-family="{FONT}" font-size="12" fill="#475569">{xtick}</text>'
        )
    lines.append(
        f'  <text x="{px0 + pw / 2:.1f}" y="332" text-anchor="middle" font-family="{FONT}" font-size="12" font-weight="600" fill="#334155">RL Optimizer Steps</text>'
    )

    lines.append(
        '  <rect x="14" y="356" width="332" height="298" rx="10" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>'
    )
    lines.append(
        f'  <text x="26" y="380" font-family="{FONT}" font-size="14" font-weight="700" fill="#0f172a">Final Pass@1 &amp; 4-Num Jump</text>'
    )

    rows = [
        ("Baseline (Step 0)", 15.0, "#94a3b8", "15.0% (4-num 2%)", "fmt 43.5% · 396 tok"),
        ("GRPO (clip 0.2)", 33.5, "#2563eb", "33.5% (4-num 23%)", "fmt 39.5% · 345 tok · 51.7m"),
        ("Dr.GRPO", 34.5, "#d97706", "34.5% (4-num 20%)", "fmt 87.5% · 202 tok · 59.3m"),
        ("DAPO+GSPO (best)", 38.5, "#0f766e", "38.5% (4-num 24%)", "fmt 75.0% · 237 tok · 43.7m"),
    ]
    bar_x0 = 26.0
    max_bar_w = 132.0
    for idx, (title, em, color, val_txt, meta_txt) in enumerate(rows):
        y = 408 + idx * 62
        bw = (em / 45.0) * max_bar_w
        lines.append(
            f'  <text x="26" y="{y}" font-family="{FONT}" font-size="12" font-weight="700" fill="#1e293b">{title}</text>'
        )
        lines.append(
            f'  <rect x="{bar_x0:.1f}" y="{y + 6}" width="{bw:.1f}" height="18" rx="4" fill="{color}"/>'
        )
        lines.append(
            f'  <text x="{bar_x0 + bw + 6:.1f}" y="{y + 19}" font-family="{FONT}" font-size="12" font-weight="700" fill="{color if idx > 0 else "#475569"}">{val_txt}</text>'
        )
        lines.append(
            f'  <text x="26" y="{y + 39}" font-family="{FONT}" font-size="12" fill="#64748b">{meta_txt}</text>'
        )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main() -> int:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    DESKTOP_OUT.write_text(_build_desktop_svg(data), encoding="utf-8", newline="\n")
    MOBILE_OUT.write_text(_build_mobile_svg(data), encoding="utf-8", newline="\n")
    print(f"Wrote {DESKTOP_OUT} and {MOBILE_OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
