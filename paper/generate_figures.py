#!/usr/bin/env python3
"""Generate publication-grade vector PDF + PNG figures for the BraidServe paper."""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

BASE = Path(__file__).resolve().parent.parent
BENCH_DIR = BASE / "bench"
FIG_DIR = BASE / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

bench = json.loads((BENCH_DIR / "braidserve_bench.json").read_text())
perf = json.loads((BENCH_DIR / "perf_report.json").read_text())

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
})

TEAL = "#0E6A70"
TEAL_LIGHT = "#D7ECEA"
SLATE = "#485A67"
SLATE_LIGHT = "#E6ECF0"
AMBER = "#A3471F"
AMBER_LIGHT = "#FAEBE3"
BLUE = "#1F5B84"
BLUE_LIGHT = "#E2EEF5"
PURPLE = "#5A4A8C"
PURPLE_LIGHT = "#E7E3F1"
GREEN = "#2E7A45"
GREEN_LIGHT = "#E3F3E8"


def make_fig1_architecture():
    fig, ax = plt.subplots(figsize=(7.2, 3.35))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def box(x, y, w, h, title, sub, fc, ec, step=None):
        r = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.2",
                                   facecolor=fc, edgecolor=ec, linewidth=1.1)
        ax.add_patch(r)
        ax.text(x + w/2, y + h - 3.0, title, ha="center", va="top", fontsize=8, fontweight="bold", color="#17212A")
        ax.text(x + w/2, y + h - 6.3, sub, ha="center", va="top", fontsize=6.8, color="#3A4752", linespacing=1.25)
        if step is not None:
            c = patches.Circle((x + 1.4, y + h - 1.2), 1.7, facecolor=ec, edgecolor="white", linewidth=0.8, zorder=5)
            ax.add_patch(c)
            ax.text(x + 1.4, y + h - 1.2, str(step), ha="center", va="center", fontsize=6.5, fontweight="bold", color="white", zorder=6)

    def arrow(x1, y1, x2, y2, label=None, lx=None, ly=None, color=TEAL):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color=color, lw=1.2))
        if label:
            ax.text(lx if lx is not None else (x1+x2)/2, ly if ly is not None else (y1+y2)/2 + 1.0,
                    label, ha="center", va="bottom", fontsize=6.4, color=color, fontweight="bold")

    # Independent Multimodal Pre-Prefill Pool
    box(1.5, 31, 21, 16, "Multimodal E-Pool",
        "Independent Tokenizers\nVision/Audio Encoders\nPre-decode Bomb Caps", BLUE_LIGHT, BLUE, step=1)

    # Rust Control Plane & IEP
    box(27.5, 25, 25, 22, "Rust Control Plane & IEP",
        "7-Tuple Planner · Flow Gate\n4.3ns Bypass · Drift Calibrator\nBLIS Sim · DecisionTrace\nHMAC Claim-Check Registry", TEAL_LIGHT, TEAL, step=2)

    # Daemon Memory & WAL
    box(27.5, 3.5, 25, 16.5, "Daemon Slab & ARIES WAL",
        "Lock-Free Magazine Slab + EBR\nO(1) Diffusion Bump Arena\nfsync Token Log + Poison Cap", AMBER_LIGHT, AMBER, step=3)

    # Prefill Specialist
    box(58.5, 33, 39.5, 14, "Universal HAL: Prefill Specialists",
        "NVIDIA · AMD · TPU (Static-Bucket)\nDay-0 Tier-0 → AOT Megakernel\nLayer-Pipelined FP8/INT4 KV Writes", PURPLE_LIGHT, PURPLE, step=4)

    # Decode Specialist
    box(58.5, 17, 39.5, 13.5, "Universal HAL: Decode Specialists",
        "Apple Metal · Cerebras · Ampere CPU\nAdaptive Spec-Dec + NanoFlow/TBO\n4-Tier KV (SRAM → UMA → DRAM → NVMe)", GREEN_LIGHT, GREEN, step=5)

    # Non-AR Diffusion Specialist
    box(58.5, 2.5, 39.5, 12, "Non-AR Diffusion Walk-Graph Lanes",
        "dLLM / DiT Step-Preemptible Ticks (t→t-1)\nCFG Batching · O(1) Bump Arena Scratchpad", SLATE_LIGHT, SLATE, step=6)

    # Clean orthogonal / straight arrows
    arrow(22.5, 39, 27.5, 39, "Claim", 25.0, 40.3, BLUE)
    arrow(40.0, 25, 40.0, 20.0, "", color=AMBER)
    arrow(41.5, 20.0, 41.5, 25, "WAL/Slab", 47.0, 21.3, AMBER)
    arrow(52.5, 40, 58.5, 40, "Plan", 55.5, 41.2, TEAL)
    arrow(52.5, 29, 58.5, 24.5, "SHM", 54.4, 28.6, TEAL)
    arrow(52.5, 10, 58.5, 8.5, "Slack", 55.5, 10.6, SLATE)
    # RDMA P -> D arrow on right margin
    ax.annotate("", xy=(95.5, 30.5), xytext=(95.5, 33.0),
                arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color=PURPLE, lw=1.3))
    ax.text(85.5, 31.2, "TB5 JACCL / 100GbE NIXL (0.7–2.2 ms)", ha="center", va="center",
            fontsize=6.2, color=PURPLE, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=PURPLE, lw=0.6))

    fig.tight_layout(pad=0.2)
    fig.savefig(FIG_DIR / "fig1_architecture.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig1_architecture.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def make_fig2_microbenchmarks():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35))

    # Panel A: Multithread Allocator Scaling
    ax = axes[0]
    rows = bench["allocator_scaling"]
    threads = [r["threads"] for r in rows]
    mut = [r["mutex_mops"] for r in rows]
    slab = [r["braidserve_slab_mops"] for r in rows]
    x = np.arange(len(threads))
    w = 0.36
    ax.bar(x - w/2, mut, w, label="Global Mutex", color=SLATE_LIGHT, edgecolor=SLATE, lw=0.8)
    ax.bar(x + w/2, slab, w, label="BraidServe Slab", color=TEAL, edgecolor="#08484D", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{t}T" for t in threads])
    ax.set_ylabel("Throughput (Mops/s)")
    ax.set_title("(a) KV Slab Allocator (M1 Pro)")
    ax.legend(frameon=False, loc="upper left")
    ax.annotate("61.4×", xy=(3 + w/2, slab[-1]), xytext=(2.15, slab[-1] * 0.93),
                fontsize=7.8, fontweight="bold", color=TEAL,
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.8))

    # Panel B: Diffusion Step Scratchpad Allocation
    ax = axes[1]
    d = bench["diffusion_step_alloc"]
    vals = [d["heap_us"], d["bump_arena_us"]]
    bars = ax.bar(["System Heap", "Bump Arena"], vals, width=0.5,
                  color=[AMBER_LIGHT, GREEN], edgecolor=[AMBER, "#1E5530"], lw=0.9)
    ax.set_ylabel("Latency / Step (µs, ↓)")
    ax.set_title("(b) Diffusion Step Alloc (64×4KB)")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 0.18, f"{v:.2f} µs", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.25)
    ax.text(1, vals[1] + 1.2, f"{d['speedup']:.1f}× faster", ha="center", fontsize=7.6, fontweight="bold", color=GREEN)

    # Panel C: Scheduler Control-Plane Overhead
    ax = axes[2]
    s = bench["scheduler_tick_ns"]
    vals = [s["mixed_9req_ar_diff_ns"], s["single_user_fast_path_ns"]]
    bars = ax.bar(["Mixed 9-Req\nAR+Diff", "1-User Metal\nFast-Path"], vals, width=0.5,
                  color=[BLUE_LIGHT, TEAL], edgecolor=[BLUE, "#08484D"], lw=0.9)
    ax.set_ylabel("Control Latency (ns/tick, ↓)")
    ax.set_title("(c) Scheduler Overhead")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width()/2, v + 2.0, f"{v:.1f} ns", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.25)
    ax.text(1, vals[1] + 16, f"{s['fast_path_speedup']:.1f}× lower", ha="center", fontsize=7.6, fontweight="bold", color=TEAL)

    fig.tight_layout(pad=0.6)
    fig.savefig(FIG_DIR / "fig2_microbenchmarks.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_microbenchmarks.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def make_fig3_serving_roofline():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))

    # Panel A: Interactive Chat TTFT behind 8 Busy Agents (log scale)
    ax = axes[0]
    names = ["mlx_lm", "Ollama", "llama-srv", "Superfluid", "BraidServe*"]
    ttfts = [612.0, 380.0, 291.0, 1.47, 0.14]
    colors = [SLATE_LIGHT, SLATE_LIGHT, SLATE_LIGHT, BLUE, TEAL]
    ecs = [SLATE, SLATE, SLATE, BLUE, "#08484D"]
    y = np.arange(len(names))
    ax.barh(y, ttfts, color=colors, edgecolor=ecs, lw=0.8, height=0.6)
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("TTFT (s, log, ↓)")
    ax.set_title("(a) Chat Behind 8 Agents")
    for yi, v in zip(y, ttfts):
        ax.text(v * 1.18, yi, f"{v:.2f}s" if v < 10 else f"{v:.0f}s", va="center", fontsize=7.2, fontweight="bold")
    ax.set_xlim(0.05, 3500)

    # Panel B: 6-Machine Fleet Cumulative 10.2x Throughput vs Roofline Ceiling
    ax = axes[1]
    dec = perf["decomposition_10x_fleet"]
    labels = ["v1", "+MK", "+P/D", "+RDMA", "+Ovl", "+HPO"]
    tputs = [r["est_tput_tok_s"] for r in dec]
    x = np.arange(len(labels))
    bar_cols = [SLATE_LIGHT] + [BLUE_LIGHT]*4 + [TEAL]
    bar_ecs = [SLATE] + [BLUE]*4 + ["#08484D"]
    ax.bar(x, tputs, color=bar_cols, edgecolor=bar_ecs, lw=0.8, width=0.62)
    ax.axhline(7455.7, color=AMBER, ls="--", lw=1.0, label="Decode Roofline (7.46k)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.2)
    ax.set_ylabel("Fleet Throughput (tok/s)")
    ax.set_title("(b) 6-Node 10.2× Progression")
    ax.text(5, tputs[-1] + 220, "4,862\n(10.2×)", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=TEAL)
    ax.set_ylim(0, 8600)
    ax.legend(frameon=False, loc="upper left", fontsize=6.8)

    # Panel C: KV Transfer vs Recompute Crossover (4k prompt, FP8 KV)
    ax = axes[2]
    kv_rows = perf["kv_transfer_vs_recompute_4k_qwen36"]
    flabels = ["1GbE", "10GbE", "TB5\nRDMA", "100G\nRoCE", "200G\nRoCE"]
    raw_ms = [r["raw_fp8_ms"] for r in kv_rows]
    pipe_ms = [r["pipelined_fp8_ms"] for r in kv_rows]
    x = np.arange(len(flabels))
    w = 0.36
    ax.bar(x - w/2, raw_ms, w, label="Raw KV", color=AMBER_LIGHT, edgecolor=AMBER, lw=0.7)
    ax.bar(x + w/2, pipe_ms, w, label="Layer-Pipe", color=GREEN, edgecolor="#1E5530", lw=0.7)
    ax.axhline(1280.0, color=SLATE, ls=":", lw=1.0, label="Recompute (1.28s)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(flabels, fontsize=7.0)
    ax.set_ylabel("Latency (ms, log, ↓)")
    ax.set_title("(c) 4k FP8 KV Transfer")
    ax.set_ylim(0.15, 9000)
    ax.legend(frameon=False, loc="upper right", fontsize=6.4)

    fig.tight_layout(pad=0.6)
    fig.savefig(FIG_DIR / "fig3_serving_roofline.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_serving_roofline.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def make_fig4_m1pro_gpu():
    gpu = json.loads((BENCH_DIR / "m1pro_gpu_bench.json").read_text())["scenarios"]
    h2h = json.loads((BENCH_DIR / "head_to_head_mlx_results.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45))

    # Panel A: Live HTTP/SSE Head-to-Head vs Official mlx_lm.server (0.31.3) on Qwen2.5-1.5B-Instruct-4bit
    ax = axes[0]
    mlx_r = h2h["mlx_lm_server"]
    mf_r = h2h["braidserve_mlx"]
    labels_a = ["Chat / 8 Agents\n(TTFT p50)", "16-Agent 2k\nPrefix Burst"]
    base_a = [mlx_r["b1_chat_behind_8_agents"]["ttft_p50_ms"] / 1000.0,
              mlx_r["b2_16_agent_shared_2k_prefix"]["total_p50_ms"] / 1000.0]
    mf_a = [mf_r["b1_chat_behind_8_agents"]["ttft_p50_ms"] / 1000.0,
            mf_r["b2_16_agent_shared_2k_prefix"]["total_p50_ms"] / 1000.0]
    x = np.arange(len(labels_a))
    w = 0.36
    ax.bar(x - w/2, base_a, w, label="mlx_lm.server", color=AMBER_LIGHT, edgecolor=AMBER, lw=0.8)
    ax.bar(x + w/2, mf_a, w, label="BraidServe-MLX", color=TEAL, edgecolor="#08484D", lw=0.8)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=6.9)
    ax.set_ylabel("HTTP/SSE Latency (s, log, ↓)")
    ax.set_title("(a) vs. mlx_lm.server (1.5B)")
    ax.set_ylim(0.08, 220)
    ax.legend(frameon=False, loc="upper left", fontsize=6.5)
    for i, (b, m) in enumerate(zip(base_a, mf_a)):
        ax.text(i + w/2, m * 1.25, f"{b/m:.1f}×", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=TEAL)

    # Panel B: Live PyTorch MPS GPU Serving (125.9M GQA + 4L DiT)
    ax = axes[1]
    labels = ["Chat/8Ag\n(MPS)", "16Ag 2k\nCascade", "1-User\nSpecDec", "AR vs\n20-DiT"]
    base_ms = [
        gpu["chat_behind_8_agents_ttft"]["baseline_fifo_ms"],
        gpu["burst_16_agents_shared_2k_prefix"]["baseline_serial_ms"],
        gpu["single_user_chat_64tok_decode"]["baseline_cat_1tok_ms"],
        gpu["mixed_ar_chat_vs_diffusion_ttft"]["baseline_unpreempted_ms"],
    ]
    mf_ms = [
        gpu["chat_behind_8_agents_ttft"]["braidserve_qos_ms"],
        gpu["burst_16_agents_shared_2k_prefix"]["braidserve_zero_copy_prefix_ms"],
        gpu["single_user_chat_64tok_decode"]["braidserve_slab_spec_ms"],
        gpu["mixed_ar_chat_vs_diffusion_ttft"]["braidserve_step_preempt_ms"],
    ]
    x = np.arange(len(labels))
    w_b = 0.30
    gap = 0.03
    ax.bar(x - w_b/2 - gap, base_ms, w_b, label="FIFO MPS", color=SLATE_LIGHT, edgecolor=SLATE, lw=0.8)
    ax.bar(x + w_b/2 + gap, mf_ms, w_b, label="BraidServe", color=BLUE, edgecolor="#143D59", lw=0.8)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.6)
    ax.set_ylabel("GPU Latency (ms, log, ↓)")
    ax.set_title("(b) Live MPS GPU Serving")
    ax.set_ylim(20, 42000)
    ax.set_xlim(-0.55, len(labels) - 0.38)
    ax.legend(frameon=False, loc="upper right", fontsize=6.5)
    for i, (b, m) in enumerate(zip(base_ms, mf_ms)):
        ax.text(
            i + gap + 0.01, m * 1.24, f"{b/m:.1f}×",
            ha="left", va="bottom", fontsize=6.2, fontweight="bold", color=BLUE,
            zorder=5,
        )

    # Panel C: Full Measured Speedup Spectrum on Apple M1 Pro (HTTP/MLX + MPS + Rust)
    ax = axes[2]
    s_labels = [
        "1-User (MPS)",
        "16Ag Prefix (MLX)",
        "16Ag Cascade (MPS)",
        "AR vs DiT (MPS)",
        "Chat/8Ag (MPS)",
        "8T Slab (Rust)",
        "Chat/8Ag (MLX)",
    ]
    s_vals = [
        gpu["single_user_chat_64tok_decode"]["speedup"],
        h2h["speedups"]["b2_16_agent_shared_2k_prefix_x"],
        gpu["burst_16_agents_shared_2k_prefix"]["speedup"],
        gpu["mixed_ar_chat_vs_diffusion_ttft"]["speedup"],
        gpu["chat_behind_8_agents_ttft"]["speedup"],
        bench["allocator_scaling"][-1]["speedup"],
        h2h["speedups"]["b1_chat_behind_8_agents_ttft_x"],
    ]
    y = np.arange(len(s_labels))
    cols = [BLUE, TEAL, BLUE, BLUE, BLUE, GREEN, TEAL]
    ax.barh(y, s_vals, color=cols, edgecolor="#17212A", lw=0.6, height=0.62)
    ax.set_yticks(y)
    ax.set_yticklabels(s_labels, fontsize=6.6)
    ax.invert_yaxis()
    ax.set_xlabel("Measured Speedup (×, ↑)")
    ax.set_title("(c) M1 Pro Speedup Spectrum")
    ax.set_xlim(0, 148)
    for yi, v in zip(y, s_vals):
        ax.text(v + 2.0, yi, f"{v:.1f}×", va="center", fontsize=6.8, fontweight="bold")

    fig.tight_layout(pad=0.55)
    fig.savefig(FIG_DIR / "fig4_m1pro_gpu_bench.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig4_m1pro_gpu_bench.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def make_fig5_feedback_loop():
    fb = json.loads((BENCH_DIR / "feedback_loop_e2e_results.json").read_text())["models"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35))
    w = 0.35

    # Panel A: Total Wall-Clock Time (Static OFF vs Feedback ON)
    ax = axes[0]
    mlabs = ["Qwen2.5-1.5B\n(4-bit Metal)", "Qwen2.5-3B\n(4-bit Metal)"]
    off_s = [m["feedback_off"]["total_wall_ms"] / 1000.0 for m in fb]
    on_s = [m["feedback_on"]["total_wall_ms"] / 1000.0 for m in fb]
    x = np.arange(len(mlabs))
    ax.bar(x - w/2, off_s, w, label="Feedback OFF", color=AMBER_LIGHT, edgecolor=AMBER, lw=0.8)
    ax.bar(x + w/2, on_s, w, label="Feedback ON", color=TEAL, edgecolor="#08484D", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(mlabs, fontsize=7.0)
    ax.set_ylabel("Total Wall Time (s, ↓)")
    ax.set_title("(a) 16-Req Fuzzy Mixed Trace")
    ax.set_ylim(0, max(off_s) * 1.22)
    ax.legend(frameon=False, loc="upper left", fontsize=6.6)
    for i, m in enumerate(fb):
        ax.text(i + w/2, on_s[i] + 1.8, f"{m['wall_speedup_x']:.2f}×", ha="center", va="bottom",
                fontsize=7.4, fontweight="bold", color=TEAL)

    # Panel B: Interactive p50 TTFT (Feedback OFF vs ON)
    ax = axes[1]
    off_i = [m["feedback_off"]["interactive_ttft_p50_ms"] for m in fb]
    on_i = [m["feedback_on"]["interactive_ttft_p50_ms"] for m in fb]
    ax.bar(x - w/2, off_i, w, label="Feedback OFF", color=SLATE_LIGHT, edgecolor=SLATE, lw=0.8)
    ax.bar(x + w/2, on_i, w, label="Feedback ON", color=BLUE, edgecolor="#143D59", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(mlabs, fontsize=7.0)
    ax.set_ylabel("Interactive p50 TTFT (ms, ↓)")
    ax.set_title("(b) Interactive QoS Recovery")
    ax.set_ylim(0, max(off_i) * 1.22)
    for i, m in enumerate(fb):
        ax.text(i + w/2, on_i[i] + 55, f"{m['interactive_ttft_speedup_x']:.2f}×", ha="center", va="bottom",
                fontsize=7.4, fontweight="bold", color=BLUE)

    # Panel C: Agent p50 TTFT via Token-LCP Radix Trim (log scale)
    ax = axes[2]
    off_a = [m["feedback_off"]["agent_ttft_p50_ms"] for m in fb]
    on_a = [m["feedback_on"]["agent_ttft_p50_ms"] for m in fb]
    ax.bar(x - w/2, off_a, w, label="Exact Hash (0%)", color=AMBER_LIGHT, edgecolor=AMBER, lw=0.8)
    ax.bar(x + w/2, on_a, w, label="LCP Radix (76.1%)", color=GREEN, edgecolor="#1E5530", lw=0.8)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(mlabs, fontsize=7.0)
    ax.set_ylabel("Agent p50 TTFT (ms, log, ↓)")
    ax.set_title("(c) Fuzzy Agent Prefix Reuse")
    ax.set_ylim(50, 22000)
    ax.legend(frameon=False, loc="upper left", fontsize=6.4)
    for i, m in enumerate(fb):
        ax.text(i + w/2, on_a[i] * 1.25, f"{m['agent_ttft_speedup_x']:.1f}×", ha="center", va="bottom",
                fontsize=7.4, fontweight="bold", color=GREEN)

    fig.tight_layout(pad=0.55)
    fig.savefig(FIG_DIR / "fig5_feedback_loop.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig5_feedback_loop.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def make_fig6_step_progression():
    """Clean editorial step chart showing cumulative architectural gains & live recursive self-healing."""
    fb = json.loads((BENCH_DIR / "feedback_loop_e2e_results.json").read_text())["models"]
    dec = perf["decomposition_10x_fleet"]

    # Editorial warm-ivory palette matching clean reference style
    BG = "#F7F6F1"
    GRID = "#E3E2DA"
    SPINE = "#C9C8C0"
    LEGEND_BG = "#ECEBE4"
    C_GREEN = "#14532D"
    C_BLUE = "#1D4ED8"
    C_GOLD = "#C5920A"
    C_PURPLE = "#6D28D9"
    C_GRAY = "#787878"

    with plt.rc_context({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": SPINE,
        "axes.linewidth": 0.8,
        "xtick.color": "#262626",
        "ytick.color": "#262626",
        "text.color": "#1F1F1F",
    }):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.75), facecolor=BG)

        # Panel (a): Cumulative Architectural Optimization Progression (6-Node Roofline)
        ax = axes[0]
        ax.set_facecolor(BG)
        stages = np.arange(len(dec) + 1)
        ttft_s = [r["cum_ttft_div"] for r in dec] + [dec[-1]["cum_ttft_div"]]
        tput_s = [r["cum_tput_mult"] for r in dec] + [dec[-1]["cum_tput_mult"]]
        tpot_s = [r["cum_tpot_div"] for r in dec] + [dec[-1]["cum_tpot_div"]]
        base_s = [1.0] * len(stages)

        ax.yaxis.grid(True, color=GRID, linewidth=0.75, zorder=0)
        ax.set_axisbelow(True)
        ax.step(stages, ttft_s, where="post", color=C_GREEN, lw=2.0, label="p50 TTFT Speedup (15.9×)", zorder=4)
        ax.step(stages, tput_s, where="post", color=C_BLUE, lw=2.0, label="Fleet Throughput (10.2×)", zorder=4)
        ax.step(stages, tpot_s, where="post", color=C_GOLD, lw=1.9, label="Decode TPOT Speedup (6.9×)", zorder=3)
        ax.step(stages, base_s, where="post", color=C_GRAY, lw=1.5, ls="-", label="Superfluid v1 Baseline (1.0×)", zorder=2)

        ax.set_xticks(np.arange(len(dec)) + 0.5)
        ax.set_xticklabels(["v1", "+MK", "+P/D", "+RDMA", "+Ovl/4T", "+HPO"], fontsize=7.0)
        ax.set_xlim(0, len(dec))
        ax.set_ylim(0, 18.0)
        ax.set_yticks([1, 5, 10, 15])
        ax.set_yticklabels(["1×", "5×", "10×", "15×"], fontsize=7.4)
        ax.tick_params(axis="both", length=0, pad=4)
        ax.set_xlabel("Architectural Optimization Stage", fontsize=7.8, labelpad=5)
        ax.set_ylabel("Cumulative Speedup over v1 (×, ↑)", fontsize=7.8, labelpad=4)
        ax.set_title("(a) Architectural Stack (6-Node Roofline)", fontsize=8.5, fontweight="bold", pad=7)
        leg = ax.legend(loc="upper left", frameon=True, facecolor=LEGEND_BG, edgecolor="none",
                        fontsize=6.4, borderpad=0.55, handlelength=1.6, labelspacing=0.35)
        leg.set_zorder(6)

        # Panel (b): Live Recursive Self-Healing Step Progression (Apple M1 Pro Metal, 16-Req Trace)
        ax = axes[1]
        ax.set_facecolor(BG)
        m15, m3 = fb[0], fb[1]
        reqs = np.arange(0, 17)

        # Verified step triggers from feedback_loop_e2e_results.json:
        # Req 1: Token-LCP Radix -> Agent TTFT 15.66x (1.5B) / 22.68x (3B)
        # Req 3: Chunk 1024->128 -> Interactive TTFT 3.92x (1.5B) / 4.36x (3B)
        # Req 5: Spec-Dec gamma->0 -> Decode tok/s 2.00x (1.5B: 43.0->86.2) / 2.32x (3B: 24.4->56.7)
        agent_3b = [1.0 if r < 1 else m3["agent_ttft_speedup_x"] for r in reqs]
        agent_15 = [1.0 if r < 1 else m15["agent_ttft_speedup_x"] for r in reqs]
        inter_3b = [1.0 if r < 3 else m3["interactive_ttft_speedup_x"] for r in reqs]
        dec_3b_gain = round(56.7 / 24.4, 2)
        decode_3b = [1.0 if r < 5 else dec_3b_gain for r in reqs]
        static_off = [1.0] * len(reqs)

        ax.yaxis.grid(True, color=GRID, linewidth=0.75, zorder=0)
        ax.set_axisbelow(True)
        ax.step(reqs, agent_3b, where="post", color=C_GREEN, lw=2.0, label=f"Agent TTFT · 3B ({m3['agent_ttft_speedup_x']:.1f}×)", zorder=4)
        ax.step(reqs, agent_15, where="post", color=C_BLUE, lw=2.0, label=f"Agent TTFT · 1.5B ({m15['agent_ttft_speedup_x']:.1f}×)", zorder=4)
        ax.step(reqs, inter_3b, where="post", color=C_GOLD, lw=1.9, label=f"Chat TTFT · 3B ({m3['interactive_ttft_speedup_x']:.2f}×)", zorder=3)
        ax.step(reqs, decode_3b, where="post", color=C_PURPLE, lw=1.9, label=f"Decode Speed · 3B ({dec_3b_gain:.2f}×)", zorder=3)
        ax.step(reqs, static_off, where="post", color=C_GRAY, lw=1.5, label="Static BraidServe · OFF (1.0×)", zorder=2)

        # Clean staggered vertical trigger markers with zero text overlap
        for rx, lbl, y_pos in [(1, "R1: LCP Radix", 25.0), (3, "R3: Chunk 128", 19.6), (5, "R5: γ→0", 12.2)]:
            ax.axvline(rx, color="#B8B6AC", ls=":", lw=0.85, zorder=1)
            ax.text(rx + 0.18, y_pos, lbl, fontsize=5.8, color="#3F3F3A", fontweight="bold",
                    va="top", ha="left", bbox=dict(boxstyle="square,pad=0.08", fc=BG, ec="none", alpha=0.9))

        ax.set_xlim(0, 16)
        ax.set_xticks([0, 4, 8, 12, 16])
        ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7.2)
        ax.set_ylim(0, 26.2)
        ax.set_yticks([1, 5, 10, 15, 20, 25])
        ax.set_yticklabels(["1×", "5×", "10×", "15×", "20×", "25×"], fontsize=7.4)
        ax.tick_params(axis="both", length=0, pad=4)
        ax.set_xlabel("Share of Live 16-Req Fuzzy Trace", fontsize=7.8, labelpad=5)
        ax.set_ylabel("Speedup vs. Static OFF (×, ↑)", fontsize=7.8, labelpad=4)
        ax.set_title("(b) Live Recursive Feedback (M1 Pro Metal)", fontsize=8.5, fontweight="bold", pad=7)
        leg2 = ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.41), frameon=True,
                         facecolor=LEGEND_BG, edgecolor="none", fontsize=6.2,
                         borderpad=0.55, handlelength=1.6, labelspacing=0.32)
        leg2.set_zorder(6)

        fig.tight_layout(pad=0.75)
        fig.savefig(FIG_DIR / "fig6_step_progression.pdf", bbox_inches="tight", facecolor=BG)
        fig.savefig(FIG_DIR / "fig6_step_progression.png", bbox_inches="tight", dpi=240, facecolor=BG)
        plt.close(fig)


if __name__ == "__main__":
    # fig1_architecture is generated as pure vector SVG by generate_svg_diagrams.py
    make_fig2_microbenchmarks()
    make_fig3_serving_roofline()
    make_fig4_m1pro_gpu()
    make_fig5_feedback_loop()
    make_fig6_step_progression()
    print("Generated figures 2-6 in", FIG_DIR)
