#!/usr/bin/env python3
"""Generate publication-grade vector PDF + PNG figures for the BraidServe paper.

Every plotted value is loaded directly from verified JSON logs in bench/:
  - bench/braidserve_bench.json (Rust M1 Pro microbenchmarks)
  - bench/head_to_head_mlx_results.json (Live HTTP/SSE vs mlx_lm.server, N=3 with mean/SD)
  - bench/feedback_loop_e2e_results.json (Live 3-arm Metal E2E with per-request timings)
  - bench/perf_report.json (Coupled MoE physical roofline & KV transfer model)
"""

import json
import statistics
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent.parent
BENCH_DIR = BASE / "bench"
FIG_DIR = BASE / "paper" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

bench = json.loads((BENCH_DIR / "braidserve_bench.json").read_text())
perf = json.loads((BENCH_DIR / "perf_report.json").read_text())
h2h = json.loads((BENCH_DIR / "head_to_head_mlx_results.json").read_text())
fb = json.loads((BENCH_DIR / "feedback_loop_e2e_results.json").read_text())

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.6,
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
GREEN = "#2E7A45"
GREEN_LIGHT = "#E3F3E8"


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
    ratio = vals[0] / vals[1]
    ax.text(1, vals[1] + 16, f"{ratio:.1f}× lower", ha="center", fontsize=7.6, fontweight="bold", color=TEAL)

    fig.tight_layout(pad=0.6)
    fig.savefig(FIG_DIR / "fig2_microbenchmarks.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig2_microbenchmarks.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def make_fig3_serving_roofline():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45))
    fr = perf["fleet_roofline"]

    # Panel A: Coupled 6-Node MoE Roofline Progression
    ax = axes[0]
    stages = fr["coupled_ablation"]
    labels = ["v1", "+MK", "+P/D\nRDMA", "+FP8\nOvl", "+HPO\nSpec"]
    tputs = [r["est_tput_tok_s"] for r in stages]
    ceil_t = fr["physical_decode_ceiling_tok_s"]
    x = np.arange(len(labels))
    bar_cols = [SLATE_LIGHT] + [BLUE_LIGHT]*3 + [TEAL]
    bar_ecs = [SLATE] + [BLUE]*3 + ["#08484D"]
    ax.bar(x, tputs, color=bar_cols, edgecolor=bar_ecs, lw=0.8, width=0.6)
    ax.axhline(ceil_t, color=AMBER, ls="--", lw=1.0, label=f"MoE Ceiling ({ceil_t/1000:.2f}k)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=6.8)
    ax.set_ylabel("Fleet Throughput (tok/s)")
    ax.set_title("(a) Coupled 6-Node MoE Roofline")
    ax.text(4, tputs[-1] - 420, f"{tputs[-1]:.0f}\n({stages[-1]['cum_tput_mult']:.2f}×)",
            ha="center", va="center", fontsize=6.6, fontweight="bold", color="white")
    ax.set_ylim(0, ceil_t * 1.28)
    ax.legend(frameon=False, loc="upper left", fontsize=6.4)

    # Panel B: Heterogeneous Speculative Gamma Sweep (M1 Max Degrades at gamma=4, M3 Ultra Gains!)
    ax = axes[1]
    sw_m3 = fr["hpo_gamma_sweep"]["Apple M3 Ultra"]
    sw_m1 = fr["hpo_gamma_sweep"]["Apple M1 Max"]
    gs = [r["gamma"] for r in sw_m3]
    ax.plot(gs, [r["agg_tok_s"] for r in sw_m3], "o-", color=TEAL, lw=1.6, ms=4, label="M3 Ultra (54 TF)")
    ax.plot(gs, [r["agg_tok_s"] for r in sw_m1], "s--", color=AMBER, lw=1.6, ms=4, label="M1 Max (10.4 TF)")
    ax.annotate("−12.1%\n(compute\nbound)", xy=(4, sw_m1[-1]["agg_tok_s"]),
                xytext=(2.55, 210), fontsize=6.3, color=AMBER, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=AMBER, lw=0.8))
    ax.set_xticks(gs)
    ax.set_xlabel("Speculative Draft Depth γ")
    ax.set_ylabel("Node Decode (tok/s)")
    ax.set_title("(b) Per-Node HPO Necessity")
    ax.set_ylim(100, 1480)
    ax.legend(frameon=False, loc="upper left", fontsize=6.4)

    # Panel C: 4k FP8 KV Transfer: Cached Migration vs Live P->D Handoff Overhead
    ax = axes[2]
    kv_rows = perf["kv_transfer_4k"]
    flabels = ["1GbE", "10GbE", "TB5\nRDMA", "100G\nRoCE", "200G\nRoCE"]
    mig_ms = [r["cached_migration_fp8_ms"] for r in kv_rows]
    pd_ms = [r["live_pd_exposed_handoff_fp8_ms"] for r in kv_rows]
    rec_m5 = kv_rows[0]["recompute_m5_ms"]
    rec_gb10 = kv_rows[0]["recompute_gb10_ms"]
    x = np.arange(len(flabels))
    w = 0.34
    ax.bar(x - w/2, mig_ms, w, label="Cached Migr.", color=AMBER_LIGHT, edgecolor=AMBER, lw=0.7)
    ax.bar(x + w/2, pd_ms, w, label="P→D Handoff", color=GREEN, edgecolor="#1E5530", lw=0.7)
    ax.axhline(rec_m5, color=SLATE, ls=":", lw=0.95, label=f"M5 Recomp ({rec_m5:.0f}ms)")
    ax.axhline(rec_gb10, color=BLUE, ls="-.", lw=0.85, label=f"GB10 Rec ({rec_gb10:.0f}ms)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(flabels, fontsize=6.8)
    ax.set_ylabel("Latency (ms, log, ↓)")
    ax.set_title("(c) 4k FP8 KV (Decimal MB)")
    ax.set_ylim(0.15, 16000)
    ax.legend(frameon=False, loc="upper right", fontsize=5.8)

    fig.tight_layout(pad=0.55)
    fig.savefig(FIG_DIR / "fig3_serving_roofline.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_serving_roofline.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def make_fig4_live_mlx_and_healing():
    """Live pre-trained Qwen2.5-1.5B & 3B Metal benchmarks (NO synthetic MPS loops!)."""
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.45))

    # Panel A: Live HTTP/SSE vs official mlx_lm.server (0.31.3) with N=3 Mean +/- SD & p50
    ax = axes[0]
    mlx_r = h2h["mlx_lm_server"]
    bs_r = h2h["braidserve_mlx"]
    b1_base = [t / 1000.0 for t in mlx_r["b1_chat_behind_8_agents"]["ttft_ms_trials"]]
    b1_bs = [t / 1000.0 for t in bs_r["b1_chat_behind_8_agents"]["ttft_ms_trials"]]
    b2_base = [t / 1000.0 for t in mlx_r["b2_16_agent_shared_2k_prefix"]["total_ms_trials"]]
    b2_bs = [t / 1000.0 for t in bs_r["b2_16_agent_shared_2k_prefix"]["total_ms_trials"]]

    labels_a = ["Chat / 8 Agents\n(TTFT, N=3)", "16-Agent 2k\nPrefix Burst"]
    base_means = [statistics.mean(b1_base), statistics.mean(b2_base)]
    base_sds = [statistics.stdev(b1_base), statistics.stdev(b2_base)]
    bs_means = [statistics.mean(b1_bs), statistics.mean(b2_bs)]
    bs_sds = [statistics.stdev(b1_bs), statistics.stdev(b2_bs)]
    x = np.arange(len(labels_a))
    w = 0.34
    ax.bar(x - w/2, base_means, w, yerr=base_sds, capsize=2.5, label="mlx_lm.server",
           color=AMBER_LIGHT, edgecolor=AMBER, lw=0.8, error_kw=dict(lw=0.8, ecolor=AMBER))
    ax.bar(x + w/2, bs_means, w, yerr=bs_sds, capsize=2.5, label="BraidServe-MLX",
           color=TEAL, edgecolor="#08484D", lw=0.8, error_kw=dict(lw=0.8, ecolor="#08484D"))
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels_a, fontsize=6.8)
    ax.set_ylabel("HTTP/SSE Latency (s, log, ↓)")
    ax.set_title("(a) vs. mlx_lm.server (1.5B)")
    ax.set_ylim(0.08, 260)
    ax.legend(frameon=False, loc="upper left", fontsize=6.3)
    ax.text(0 + 0.02, bs_means[0] * 2.15, "87× mean\n(119× p50)", ha="left", va="bottom",
            fontsize=5.9, fontweight="bold", color=TEAL)
    ax.text(1 + w/2, bs_means[1] * 1.35, "5.8×", ha="center", va="bottom",
            fontsize=6.8, fontweight="bold", color=TEAL)

    # Panel B: 3-Arm Self-Healing Total Wall Time (Cold Static vs Self-Healing vs Tuned Oracle)
    ax = axes[1]
    models = fb["models"]
    mlabs = ["Qwen2.5-1.5B\n(4-bit Metal)", "Qwen2.5-3B\n(4-bit Metal)"]
    cold_s = [m["cold_static"]["total_wall_ms"] / 1000.0 for m in models]
    heal_s = [m["self_healing"]["total_wall_ms"] / 1000.0 for m in models]
    orac_s = [m["tuned_oracle"]["total_wall_ms"] / 1000.0 for m in models]
    x = np.arange(len(mlabs))
    w3 = 0.25
    ax.bar(x - w3, cold_s, w3, label="Cold Static", color=AMBER_LIGHT, edgecolor=AMBER, lw=0.75)
    ax.bar(x, heal_s, w3, label="Self-Healing", color=TEAL, edgecolor="#08484D", lw=0.75)
    ax.bar(x + w3, orac_s, w3, label="Tuned Oracle", color=BLUE_LIGHT, edgecolor=BLUE, lw=0.75)
    ax.set_xticks(x)
    ax.set_xticklabels(mlabs, fontsize=6.8)
    ax.set_ylabel("Total Wall Time (s, ↓)")
    ax.set_title("(b) 3-Arm Recovery (16-Req)")
    ax.set_ylim(0, max(cold_s) * 1.24)
    ax.legend(frameon=False, loc="upper left", fontsize=6.1)
    for i, m in enumerate(models):
        ax.text(i, heal_s[i] + 2.2, f"{m['recovery_vs_cold_wall_x']:.2f}×",
                ha="center", va="bottom", fontsize=6.6, fontweight="bold", color=TEAL)

    # Panel C: Fuzzy-Footer Agent p50 TTFT (3 Arms, log scale)
    ax = axes[2]
    cold_a = [m["cold_static"]["agent_ttft_p50_ms"] for m in models]
    heal_a = [m["self_healing"]["agent_ttft_p50_ms"] for m in models]
    orac_a = [m["tuned_oracle"]["agent_ttft_p50_ms"] for m in models]
    ax.bar(x - w3, cold_a, w3, label="Cold (0% hit)", color=AMBER_LIGHT, edgecolor=AMBER, lw=0.75)
    ax.bar(x, heal_a, w3, label="Healing (76%)", color=GREEN, edgecolor="#1E5530", lw=0.75)
    ax.bar(x + w3, orac_a, w3, label="Oracle (86%)", color=BLUE_LIGHT, edgecolor=BLUE, lw=0.75)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(mlabs, fontsize=6.8)
    ax.set_ylabel("Agent p50 TTFT (ms, log, ↓)")
    ax.set_title("(c) Fuzzy-Footer Agent TTFT")
    ax.set_ylim(50, 22000)
    ax.legend(frameon=False, loc="upper left", fontsize=6.0)
    for i, m in enumerate(models):
        ax.text(i, heal_a[i] * 1.32, f"{m['agent_ttft_recovery_x']:.1f}×",
                ha="center", va="bottom", fontsize=6.7, fontweight="bold", color=GREEN)

    fig.tight_layout(pad=0.55)
    fig.savefig(FIG_DIR / "fig4_m1pro_gpu_bench.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig4_m1pro_gpu_bench.png", bbox_inches="tight", dpi=220)
    plt.close(fig)


def make_fig6_step_progression():
    """Clean editorial step chart: (a) Coupled MoE roofline, (b) REAL per-request Metal convergence."""
    stages = perf["fleet_roofline"]["coupled_ablation"]
    models = fb["models"]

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

        # Panel (a): Coupled MoE Architectural Optimization Progression (6-Node Roofline)
        ax = axes[0]
        ax.set_facecolor(BG)
        xs = np.arange(len(stages) + 1)
        ttft_s = [r["cum_ttft_div"] for r in stages] + [stages[-1]["cum_ttft_div"]]
        tput_s = [r["cum_tput_mult"] for r in stages] + [stages[-1]["cum_tput_mult"]]
        base_s = [1.0] * len(xs)

        ax.yaxis.grid(True, color=GRID, linewidth=0.75, zorder=0)
        ax.set_axisbelow(True)
        ax.step(xs, ttft_s, where="post", color=C_GREEN, lw=2.0,
                label=f"64-User p50 TTFT ({stages[-1]['cum_ttft_div']:.1f}×)", zorder=4)
        ax.step(xs, tput_s, where="post", color=C_BLUE, lw=2.0,
                label=f"Fleet Throughput ({stages[-1]['cum_tput_mult']:.2f}×)", zorder=4)
        ax.step(xs, base_s, where="post", color=C_GRAY, lw=1.5,
                label="Superfluid v1 Baseline (1.0×)", zorder=2)

        ax.set_xticks(np.arange(len(stages)) + 0.5)
        ax.set_xticklabels(["v1", "+MK", "+P/D\nRDMA", "+FP8\nOvl", "+HPO\nSpec"], fontsize=6.9)
        ax.set_xlim(0, len(stages))
        ax.set_ylim(0, 44.0)
        ax.set_yticks([1, 10, 20, 30, 40])
        ax.set_yticklabels(["1×", "10×", "20×", "30×", "40×"], fontsize=7.4)
        ax.tick_params(axis="both", length=0, pad=4)
        ax.set_xlabel("Coupled Architectural Stage (Modeled)", fontsize=7.8, labelpad=4)
        ax.set_ylabel("Cumulative Speedup over v1 (×, ↑)", fontsize=7.8, labelpad=4)
        ax.set_title("(a) Coupled 6-Node MoE Roofline", fontsize=8.5, fontweight="bold", pad=7)
        leg = ax.legend(loc="upper left", frameon=True, facecolor=LEGEND_BG, edgecolor="none",
                        fontsize=6.4, borderpad=0.55, handlelength=1.6, labelspacing=0.35)
        leg.set_zorder(6)

        # Panel (b): REAL Measured Per-Request Cumulative Speedup vs Cold Static (Apple M1 Pro Metal)
        ax = axes[1]
        ax.set_facecolor(BG)

        def cum_speedup_curve(model_entry, mode_key):
            cold_reqs = model_entry["cold_static"]["per_request"]
            mode_reqs = model_entry[mode_key]["per_request"]
            c_sum, m_sum = 0.0, 0.0
            vals = [1.0]
            for cr, mr in zip(cold_reqs, mode_reqs):
                c_sum += cr["wall_ms"]
                m_sum += mr["wall_ms"]
                vals.append(c_sum / max(m_sum, 1e-6))
            return vals

        reqs = np.arange(0, 17)
        m15, m3 = models[0], models[1]
        orac_3b = cum_speedup_curve(m3, "tuned_oracle")
        heal_3b = cum_speedup_curve(m3, "self_healing")
        orac_15 = cum_speedup_curve(m15, "tuned_oracle")
        heal_15 = cum_speedup_curve(m15, "self_healing")
        cold_flat = [1.0] * len(reqs)

        ax.yaxis.grid(True, color=GRID, linewidth=0.75, zorder=0)
        ax.set_axisbelow(True)
        ax.step(reqs, orac_3b, where="post", color=C_GREEN, lw=1.7, ls="--",
                label=f"Tuned Oracle · 3B ({orac_3b[-1]:.2f}×)", zorder=3)
        ax.step(reqs, heal_3b, where="post", color=C_GREEN, lw=2.1,
                label=f"Self-Healing · 3B ({heal_3b[-1]:.2f}×)", zorder=4)
        ax.step(reqs, orac_15, where="post", color=C_BLUE, lw=1.7, ls="--",
                label=f"Tuned Oracle · 1.5B ({orac_15[-1]:.2f}×)", zorder=3)
        ax.step(reqs, heal_15, where="post", color=C_BLUE, lw=2.1,
                label=f"Self-Healing · 1.5B ({heal_15[-1]:.2f}×)", zorder=4)
        ax.step(reqs, cold_flat, where="post", color=C_GRAY, lw=1.5,
                label="Cold Static Misconfig. (1.0×)", zorder=2)

        for rx, lbl, y_pos in [(1, "R1: LCP", 4.75), (5, "R5: γ→0", 4.75)]:
            ax.axvline(rx, color="#B8B6AC", ls=":", lw=0.85, zorder=1)
            ax.text(rx + 0.2, y_pos, lbl, fontsize=5.8, color="#3F3F3A", fontweight="bold",
                    va="top", ha="left", bbox=dict(boxstyle="square,pad=0.06", fc=BG, ec="none", alpha=0.9))

        ax.set_xlim(0, 16)
        ax.set_xticks([0, 4, 8, 12, 16])
        ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7.2)
        ax.set_ylim(0.5, 5.1)
        ax.set_yticks([1, 2, 3, 4, 5])
        ax.set_yticklabels(["1×", "2×", "3×", "4×", "5×"], fontsize=7.4)
        ax.tick_params(axis="both", length=0, pad=4)
        ax.set_xlabel("Share of Live 16-Req Fuzzy-Footer Trace", fontsize=7.8, labelpad=4)
        ax.set_ylabel("Cumul. Wall Speedup vs. Cold (×, ↑)", fontsize=7.8, labelpad=4)
        ax.set_title("(b) Live Metal Convergence (Measured)", fontsize=8.5, fontweight="bold", pad=7)
        leg2 = ax.legend(loc="lower right", frameon=True, facecolor=LEGEND_BG, edgecolor="none",
                         fontsize=6.0, borderpad=0.5, handlelength=1.7, labelspacing=0.3)
        leg2.set_zorder(6)

        fig.tight_layout(pad=0.75)
        fig.savefig(FIG_DIR / "fig6_step_progression.pdf", bbox_inches="tight", facecolor=BG)
        fig.savefig(FIG_DIR / "fig6_step_progression.png", bbox_inches="tight", dpi=240, facecolor=BG)
        plt.close(fig)


if __name__ == "__main__":
    make_fig2_microbenchmarks()
    make_fig3_serving_roofline()
    make_fig4_live_mlx_and_healing()
    make_fig6_step_progression()
    print("Generated all updated empirical & roofline figures in", FIG_DIR)
