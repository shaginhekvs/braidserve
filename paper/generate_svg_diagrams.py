#!/usr/bin/env python3
"""
Generate publication-grade, Transformer-Explainer-inspired vector SVG diagrams
(airy pure-white canvas, translucent cubic-Bezier Sankey flow ribbons, soft-shadowed
white cards with colored accent strips, stacked depth cards for multi-replica pools,
zero heavy dark borders) and export to vector PDF + crisp PNG via rsvg-convert.
"""

import html as _html
import subprocess
from pathlib import Path

FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def ribbon(x1, y1a, y1b, x2, y2a, y2b, fill, opacity="0.32"):
    """Smooth horizontal cubic-Bezier Sankey ribbon between two vertical spans."""
    cx = (x1 + x2) / 2.0
    return (
        f'<path d="M {x1},{y1a} C {cx},{y1a} {cx},{y2a} {x2},{y2a} '
        f'L {x2},{y2b} C {cx},{y2b} {cx},{y1b} {x1},{y1b} Z" '
        f'fill="{fill}" fill-opacity="{opacity}"/>'
    )


def stacked_card(x, y, w, h, accent, title, lines, badge=None, depth=3):
    """Transformer-Explainer-style crisp white card with subtle stacked depth behind it."""
    out = []
    for d in range(depth, 0, -1):
        off = d * 3.5
        op = 0.35 + (depth - d) * 0.18
        out.append(
            f'<rect x="{x + off}" y="{y + off}" width="{w}" height="{h}" rx="8" '
            f'fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1" opacity="{op:.2f}"/>'
        )
    out.append(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" '
        f'fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1.1" filter="url(#softShadow)"/>'
    )
    # Left colored accent pill strip
    out.append(
        f'<rect x="{x}" y="{y + 10}" width="4.5" height="{h - 20}" rx="2.2" fill="{accent}"/>'
    )
    out.append(
        f'<text x="{x + 15}" y="{y + 23}" class="card-title">{_html.escape(title)}</text>'
    )
    if badge:
        bw = len(badge) * 5.7 + 14
        out.append(
            f'<rect x="{x + w - bw - 10}" y="{y + 10}" width="{bw}" height="17" rx="8.5" '
            f'fill="{accent}" fill-opacity="0.12"/>'
        )
        out.append(
            f'<text x="{x + w - bw/2 - 10}" y="{y + 21.5}" text-anchor="middle" '
            f'class="pill" fill="{accent}">{_html.escape(badge)}</text>'
        )
    cy = y + 41
    for ln in lines:
        out.append(f'<text x="{x + 15}" y="{cy}" class="card-sub">{_html.escape(ln)}</text>')
        cy += 15.5
    return "\n".join(out)


COMMON_DEFS = """
  <defs>
    <filter id="softShadow" x="-8%" y="-10%" width="120%" height="128%">
      <feDropShadow dx="0" dy="3" stdDeviation="5" flood-color="#0F172A" flood-opacity="0.06"/>
    </filter>
    <linearGradient id="gBlue" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#60A5FA"/><stop offset="100%" stop-color="#818CF8"/>
    </linearGradient>
    <linearGradient id="gIndigo" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#818CF8"/><stop offset="100%" stop-color="#A78BFA"/>
    </linearGradient>
    <linearGradient id="gRose" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#F472B6"/><stop offset="100%" stop-color="#FB7185"/>
    </linearGradient>
    <linearGradient id="gMint" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#34D399"/><stop offset="100%" stop-color="#2DD4BF"/>
    </linearGradient>
    <linearGradient id="gViolet" x1="0" y1="0" x2="1" y2="0">
      <stop offset="0%" stop-color="#A78BFA"/><stop offset="100%" stop-color="#38BDF8"/>
    </linearGradient>
    <linearGradient id="gAmber" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#FBBF24"/><stop offset="100%" stop-color="#F59E0B"/>
    </linearGradient>
    <marker id="arrTeal" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M0,1 L9,5 L0,9 z" fill="#0D9488"/>
    </marker>
    <marker id="arrViolet" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M0,1 L9,5 L0,9 z" fill="#7C3AED"/>
    </marker>
    <marker id="arrBlue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M0,1 L9,5 L0,9 z" fill="#2563EB"/>
    </marker>
  </defs>
  <style>
    text { font-family: "Helvetica Neue", "Inter", "SF Pro Display", Arial, sans-serif; }
    .col-hdr { font-size: 11.5px; font-weight: 600; fill: #64748B; letter-spacing: 0.03em; }
    .card-title { font-size: 12.5px; font-weight: 700; fill: #0F172A; }
    .card-sub { font-size: 10.5px; fill: #475569; }
    .pill { font-size: 9.2px; font-weight: 700; letter-spacing: 0.02em; }
    .tok-lbl { font-size: 11px; font-weight: 600; fill: #334155; }
    .tok-sub { font-size: 9.5px; fill: #64748B; }
    .flow-lbl { font-size: 9.5px; font-weight: 600; }
    .out-val { font-size: 10.5px; font-weight: 700; fill: #0F172A; }
  </style>
"""


def build_fig1_architecture_svg():
    # Pure white airy canvas, 1160 x 455
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 455" width="1160" height="455">',
        COMMON_DEFS,
        '<rect width="1160" height="455" fill="#FFFFFF"/>',
        # Column headers (muted editorial sans-serif like Transformer Explainer)
        '<text x="18"  y="26" class="col-hdr">1 · Mixed Ingress</text>',
        '<text x="198" y="26" class="col-hdr">2 · Multimodal E-Pool</text>',
        '<text x="422" y="26" class="col-hdr">3 · Rust Control Plane &amp; IEP</text>',
        '<text x="722" y="26" class="col-hdr">4 · Universal 6-Vendor HAL</text>',
        '<text x="1028" y="26" class="col-hdr">5 · Durable Output</text>',
    ]

    # --- Translucent Sankey Flow Ribbons (drawn underneath cards) ---
    # 1-User Interactive Fast-Path graceful top bypass ribbon (from Ingress -> Control -> Decode)
    parts.append(
        '<path d="M 152,82 C 235,34 335,34 422,82 L 422,96 C 335,48 235,48 152,96 Z" '
        'fill="url(#gBlue)" fill-opacity="0.26"/>'
    )
    parts.append('<text x="288" y="47" text-anchor="middle" class="flow-lbl" fill="#2563EB">1-User Fast-Path Bypass (4.3 ns)</text>')

    # Ingress -> E-Pool ribbons
    parts.append(ribbon(152, 134, 162, 198, 108, 134, "url(#gIndigo)", "0.26"))
    parts.append(ribbon(152, 204, 232, 198, 140, 168, "url(#gRose)", "0.28"))
    parts.append(ribbon(152, 276, 304, 198, 174, 196, "url(#gMint)", "0.26"))

    # E-Pool -> Rust Control Plane ribbon (Claim Checks)
    parts.append(ribbon(368, 104, 196, 422, 104, 198, "url(#gIndigo)", "0.22"))
    parts.append('<text x="395" y="96" text-anchor="middle" class="flow-lbl" fill="#4F46E5">HMAC</text>')
    parts.append('<text x="395" y="108" text-anchor="middle" class="flow-lbl" fill="#4F46E5">Claims</text>')

    # Control Plane <-> Daemon Slab & ARIES WAL vertical translucent band
    parts.append(
        '<rect x="520" y="246" width="54" height="58" fill="url(#gAmber)" fill-opacity="0.22"/>'
    )
    parts.append('<text x="582" y="278" class="flow-lbl" fill="#B45309">SHM Rings · fsync WAL</text>')

    # Control Plane -> 3 HAL Specialist Pools (Prefill, Decode, Diffusion)
    parts.append(ribbon(666, 92, 136, 722, 74, 124, "url(#gViolet)", "0.26"))
    parts.append(ribbon(666, 144, 192, 722, 192, 242, "url(#gMint)", "0.28"))
    parts.append(ribbon(666, 198, 236, 722, 326, 366, "url(#gBlue)", "0.24"))

    # Layer-Pipelined RDMA KV Ribbon curving cleanly from Prefill -> Decode on left-inner gap
    parts.append(
        '<path d="M 855,152 C 855,174 855,174 855,188" stroke="#7C3AED" stroke-width="2.2" '
        'fill="none" marker-end="url(#arrViolet)"/>'
    )
    parts.append(
        '<rect x="752" y="159" width="212" height="19" rx="9.5" fill="#F5F3FF" stroke="#DDD6FE" stroke-width="1"/>'
    )
    parts.append(
        '<text x="858" y="172" text-anchor="middle" class="pill" fill="#6D28D9">TB5 JACCL / 100GbE NIXL · 0.7–2.2 ms</text>'
    )

    # HAL Pools -> Output Stream bars (Sankey fan-out like Transformer Explainer probabilities)
    parts.append(ribbon(972, 200, 260, 1028, 102, 146, "url(#gMint)", "0.26"))
    parts.append(ribbon(972, 224, 274, 1028, 174, 212, "url(#gBlue)", "0.22"))
    parts.append(ribbon(972, 336, 382, 1028, 246, 284, "url(#gIndigo)", "0.22"))

    # --- Column 1: Clean Input Token/Workload Pills ---
    inputs = [
        (72,  "#2563EB", "Interactive Chat", "QoS 0 · human"),
        (134, "#4F46E5", "Fuzzy Agents", "QoS 2 · 2k+ ctx"),
        (204, "#DB2777", "Vision / Audio", "images · speech"),
        (276, "#059669", "Non-AR Diffusion", "dLLM · DiT steps"),
    ]
    for y, col, lbl, sub in inputs:
        parts.append(
            f'<rect x="18" y="{y}" width="134" height="44" rx="7" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1" filter="url(#softShadow)"/>'
        )
        parts.append(f'<rect x="145" y="{y + 6}" width="7" height="32" rx="3.5" fill="{col}" fill-opacity="0.85"/>')
        parts.append(f'<text x="28" y="{y + 19}" class="tok-lbl">{lbl}</text>')
        parts.append(f'<text x="28" y="{y + 34}" class="tok-sub">{sub}</text>')

    # --- Column 2: Multimodal E-Pool Card ---
    parts.append(stacked_card(
        198, 86, 170, 132, "#DB2777", "Encoder Pool",
        [
            "Stateless Tokenizers",
            "ViT / Whisper Encoders",
            "Pre-decode Bomb Caps",
            "Zero RDMA rkey access",
            "TTL Lease Quota Pool",
        ],
        badge="E-STAGE", depth=2
    ))

    # --- Column 3: Rust Control Plane & IEP + Daemon Slab/WAL ---
    parts.append(stacked_card(
        422, 68, 244, 178, "#0D9488", "Rust Control Plane & IEP",
        [
            "7-Tuple Walk-Graph Planner",
            "Bounded Flow Gate + Drain",
            "Online EWMA Drift Calibrator",
            "Closed-Loop Feedback HPO",
            "Unified AR + Diffusion Ticks",
            "BLIS Simulator · DecisionTrace",
        ],
        badge="ZERO-GIL", depth=0
    ))

    parts.append(stacked_card(
        422, 304, 244, 126, "#D97706", "Daemon Slab & ARIES WAL",
        [
            "Lock-Free Magazine Slab (61.4×)",
            "3-Epoch EBR (0 RDMA UAF)",
            "O(1) Diffusion Bump Arena (13.4×)",
            "fsync Token Log · Poison Cap",
        ],
        badge="DURABLE", depth=0
    ))

    # --- Column 4: Universal 6-Vendor HAL Stacked Specialist Pools ---
    parts.append(stacked_card(
        722, 58, 244, 94, "#7C3AED", "Prefill Specialists (HAL)",
        [
            "NVIDIA GB10 · AMD MI300X · TPU",
            "Static-Bucket (XLA) & Ragged",
            "Day-0 Tier-0 → AOT Megakernel",
        ],
        badge="COMPUTE", depth=3
    ))

    parts.append(stacked_card(
        722, 188, 244, 102, "#059669", "Decode Specialists (HAL)",
        [
            "Apple Metal · Cerebras · Ampere",
            "Adaptive Spec-Dec · NanoFlow",
            "4-Tier KV (SRAM→UMA→NVMe)",
        ],
        badge="BANDWIDTH", depth=3
    ))

    parts.append(stacked_card(
        722, 316, 244, 88, "#2563EB", "Non-AR Diffusion Lanes",
        [
            "dLLM / DiT Step-Preempt (t→t−1)",
            "CFG Batch · O(1) Bump Scratch",
        ],
        badge="SLACK", depth=2
    ))

    # --- Column 5: Crisp Output Metric Bars (Transformer Explainer style) ---
    outputs = [
        (102, "#0D9488", 98, "119.1× TTFT", "vs mlx_lm.server"),
        (174, "#2563EB", 82, "10.2× Fleet", "4,862 tok/s (65% ceil)"),
        (246, "#4F46E5", 66, "0 Duplicates", "ARIES WAL fsync"),
        (318, "#059669", 54, "100% Cover", "1,090/1,090 lines"),
    ]
    for y, col, bw, val, sub in outputs:
        parts.append(f'<text x="1028" y="{y + 12}" class="out-val">{val}</text>')
        parts.append(f'<rect x="1028" y="{y + 18}" width="114" height="7" rx="3.5" fill="#F1F5F9"/>')
        parts.append(f'<rect x="1028" y="{y + 18}" width="{bw}" height="7" rx="3.5" fill="{col}" fill-opacity="0.82"/>')
        parts.append(f'<text x="1028" y="{y + 39}" class="tok-sub">{sub}</text>')

    parts.append("</svg>")
    svg_path = FIG_DIR / "fig1_architecture.svg"
    svg_path.write_text("\n".join(parts))
    return svg_path


def build_fig_feedback_svg():
    """Transformer-Explainer-style diagram of BraidServe's 3-Level Recursive Self-Healing Feedback Loop."""
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 445" width="1160" height="445">',
        COMMON_DEFS,
        '<rect width="1160" height="445" fill="#FFFFFF"/>',
        '<text x="20" y="26" class="col-hdr">BraidServe · 3-Level Recursive Self-Healing Control Loops (Inner ms · Middle s · Outer s–min)</text>',
    ]

    # --- Forward Spine Ribbons (y = 195..245) ---
    parts.append(ribbon(182, 198, 242, 250, 194, 246, "url(#gBlue)", "0.24"))
    parts.append(ribbon(462, 194, 246, 530, 194, 246, "url(#gMint)", "0.26"))
    parts.append(ribbon(748, 194, 246, 816, 194, 246, "url(#gIndigo)", "0.24"))
    parts.append(ribbon(1018, 200, 240, 1062, 200, 240, "url(#gMint)", "0.30"))

    # --- LOOP 1 (INNER · MS · TEAL/EMERALD): arches just above spine (y ~ 118) ---
    parts.append(
        '<path d="M 915,172 C 915,112 360,112 360,172" fill="none" stroke="#0D9488" '
        'stroke-width="14" stroke-opacity="0.16" stroke-linecap="round"/>'
    )
    parts.append(
        '<path d="M 915,172 C 915,112 360,112 360,172" fill="none" stroke="#0D9488" '
        'stroke-width="2" stroke-dasharray="6 4" marker-end="url(#arrTeal)"/>'
    )
    parts.append(
        '<rect x="386" y="76" width="504" height="58" rx="9" fill="#FFFFFF" stroke="#99F6E4" stroke-width="1.2" filter="url(#softShadow)"/>'
    )
    parts.append('<rect x="386" y="84" width="4.5" height="42" rx="2.2" fill="#0D9488"/>')
    parts.append('<text x="400" y="96" class="card-title">Loop 1 · Inner Execution Self-Healing (ms / per-tick)</text>')
    parts.append('<rect x="758" y="83" width="122" height="17" rx="8.5" fill="#0D9488" fill-opacity="0.13"/>')
    parts.append('<text x="819" y="94.5" text-anchor="middle" class="pill" fill="#0D9488">+2.98×–3.04× LIVE</text>')
    parts.append('<text x="400" y="113" class="card-sub">exact_hit &lt; 0.40 → Token-LCP Radix Trim (0%→76.1%)  ·  TTFT &gt; 220ms → Chunk 1024→128</text>')
    parts.append('<text x="400" y="127" class="card-sub">spec_tok/s &lt; base → Disable Heavy Draft (γ→0)  ·  KV Full → Atomic Plan Halving</text>')

    # --- LOOP 2 (MIDDLE · SECONDS · VIOLET/ROSE): arches below spine (y ~ 310) ---
    parts.append(
        '<path d="M 915,274 C 915,326 360,326 360,274" fill="none" stroke="#7C3AED" '
        'stroke-width="14" stroke-opacity="0.14" stroke-linecap="round"/>'
    )
    parts.append(
        '<path d="M 915,274 C 915,326 360,326 360,274" fill="none" stroke="#7C3AED" '
        'stroke-width="2" stroke-dasharray="6 4" marker-end="url(#arrViolet)"/>'
    )
    parts.append(
        '<rect x="386" y="294" width="504" height="58" rx="9" fill="#FFFFFF" stroke="#DDD6FE" stroke-width="1.2" filter="url(#softShadow)"/>'
    )
    parts.append('<rect x="386" y="302" width="4.5" height="42" rx="2.2" fill="#7C3AED"/>')
    parts.append('<text x="400" y="314" class="card-title">Loop 2 · Middle Process &amp; Fabric Self-Healing (seconds)</text>')
    parts.append('<rect x="768" y="301" width="112" height="17" rx="8.5" fill="#7C3AED" fill-opacity="0.12"/>')
    parts.append('<text x="824" y="312.5" text-anchor="middle" class="pill" fill="#7C3AED">0 DUPLICATES</text>')
    parts.append('<text x="400" y="331" class="card-sub">Worker Crash → &lt;5ms Slab IPC + ARIES WAL Resume  ·  Faults ≥ 2 → Poison-Pill Quarantine</text>')
    parts.append('<text x="400" y="345" class="card-sub">EWMA Drift &gt; 25% → Physical Roofline Fallback  ·  RDMA Timeout → Noise-TCP WAL</text>')

    # --- LOOP 3 (OUTER · S–MIN · BLUE): wide bottom meta-control loop (y ~ 405) ---
    parts.append(
        '<path d="M 960,274 C 960,412 295,412 295,274" fill="none" stroke="#2563EB" '
        'stroke-width="12" stroke-opacity="0.11" stroke-linecap="round"/>'
    )
    parts.append(
        '<path d="M 960,274 C 960,412 295,412 295,274" fill="none" stroke="#2563EB" '
        'stroke-width="1.8" stroke-dasharray="4 4" marker-end="url(#arrBlue)"/>'
    )
    parts.append(
        '<rect x="336" y="372" width="604" height="54" rx="9" fill="#FFFFFF" stroke="#BFDBFE" stroke-width="1.2" filter="url(#softShadow)"/>'
    )
    parts.append('<rect x="336" y="380" width="4.5" height="38" rx="2.2" fill="#2563EB"/>')
    parts.append('<text x="350" y="392" class="card-title">Loop 3 · Outer Meta-Control Self-Healing (seconds – minutes)</text>')
    parts.append('<rect x="810" y="379" width="120" height="17" rx="8.5" fill="#2563EB" fill-opacity="0.12"/>')
    parts.append('<text x="870" y="390.5" text-anchor="middle" class="pill" fill="#2563EB">&lt;100ms P↔D FLIP</text>')
    parts.append('<text x="350" y="409" class="card-sub">KV Occ &gt; 85% → Saturation Escape Valve  ·  Bounded Flow Gate + Revision-Aware Drain</text>')
    parts.append('<text x="350" y="422" class="card-sub">BLIS In-Process Simulator → Pre-validates P:D Pool Ratios &amp; Shapes Feasible Plan Set</text>')

    # --- Center Forward Spine Cards ---
    parts.append(stacked_card(
        20, 174, 162, 96, "#2563EB", "Fuzzy Mixed Stream",
        [
            "Dynamic Agent Headers",
            "Stochastic Human Chat",
            "Non-AR Diffusion Jobs",
        ],
        depth=2
    ))
    parts.append(stacked_card(
        250, 172, 212, 102, "#0D9488", "Rust IEP & Scheduler",
        [
            "Live Chunk & γ Knobs",
            "Token-LCP Radix Index",
            "Bounded Flow Gate",
            "Poison-Pill Quarantine",
        ],
        depth=0
    ))
    parts.append(stacked_card(
        530, 172, 218, 102, "#059669", "6-Vendor HAL Workers",
        [
            "Apple Metal · GB10 · TPU",
            "AOT Megakernel / Tier-0",
            "Lock-Free Slab + EBR",
            "ARIES WAL fsync",
        ],
        depth=2
    ))
    parts.append(stacked_card(
        816, 172, 202, 102, "#4F46E5", "Telemetry & Probes",
        [
            "prefix_hit_rate · ttft_ewma",
            "spec_tok_s vs base_tok_s",
            "ewma_drift · fault_count",
            "DecisionTrace Spans",
        ],
        depth=0
    ))

    # Right output pill
    parts.append(
        '<rect x="1062" y="184" width="84" height="74" rx="8" fill="#ECFDF5" stroke="#A7F3D0" stroke-width="1.2"/>'
    )
    parts.append('<text x="1104" y="210" text-anchor="middle" class="card-title" fill="#047857">Healed</text>')
    parts.append('<text x="1104" y="226" text-anchor="middle" class="card-title" fill="#047857">Stream</text>')
    parts.append('<text x="1104" y="244" text-anchor="middle" class="pill" fill="#059669">0 DROPPED</text>')

    parts.append("</svg>")
    svg_path = FIG_DIR / "fig_feedback_architecture.svg"
    svg_path.write_text("\n".join(parts))
    return svg_path


def export_svg(svg_path: Path):
    pdf_path = svg_path.with_suffix(".pdf")
    png_path = svg_path.with_suffix(".png")
    subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(pdf_path), str(svg_path)], check=True)
    subprocess.run(["rsvg-convert", "-f", "png", "-z", "2.2", "-o", str(png_path), str(svg_path)], check=True)
    print(f"Exported {pdf_path.name} ({pdf_path.stat().st_size//1024} KB) and {png_path.name} ({png_path.stat().st_size//1024} KB)")


if __name__ == "__main__":
    export_svg(build_fig1_architecture_svg())
    export_svg(build_fig_feedback_svg())
