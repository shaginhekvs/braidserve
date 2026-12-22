<p align="center">
  <img src="docs/assets/braidserve-logo.svg" alt="BraidServe Logo" width="110" />
</p>

<h1 align="center">BraidServe</h1>

<p align="center">
  <strong>A Recursive Self-Healing, Lock-Free Control Plane for Unified Autoregressive, Diffusion, and Multimodal Inference on Heterogeneous Hardware</strong><br/>
  <a href="https://shaginhekvs.github.io/braidserve/">Website &amp; Docs</a> &middot;
  <a href="CONTRIBUTING.md">Contributing</a> &middot;
  <a href="AGENTS.md">Contributor &amp; Agent Guide</a> &middot;
  <a href="paper/braidserve_paper.pdf">Research Paper (PDF)</a>
</p>

Modern AI serving has outgrown single-tier, homogeneous clusters: real deployments must serve **multi-tiered workloads**—latency-critical interactive chat, long-context autonomous agents, background batch jobs, non-autoregressive (Non-AR) diffusion, and multimodal encoders—across **heterogeneous hardware fleets** spanning unified-memory workstations, multi-vendor accelerators (**Google TPU, NVIDIA, AMD GPU, Cerebras WSE, Apple Silicon, Ampere ARM64**), and mixed memory/interconnect fabrics.

**BraidServe** unites a lock-free Rust control plane (`braidserve-core`), a seven-tuple Inference Execution Planner (IEP), persistent AOT megakernel workers, layer-pipelined RDMA KV transfer, ARIES WAL crash recovery, and **three nested recursive self-healing loops** into an irreducible six-module core verified at **100.00% LLVM line and function coverage (31/31 tests)**.

> **Why "BraidServe"?** Like a physical braid that weaves distinct strands into a single high-strength rope, **BraidServe** weaves multi-tiered AI workloads (interactive chat, long-context agents, Non-AR diffusion, multimodal encoders) and heterogeneous accelerators (TPU, NVIDIA, AMD, Cerebras, Apple Silicon, ARM64) into one resilient, self-healing execution stream.

![BraidServe Six-Stage Unified Architecture](paper/figures/fig1_architecture.png)

## Key Verified Results

| Evaluation Tier | Workload / Primitive | Baseline | BraidServe | Speedup |
| :--- | :--- | :---: | :---: | :---: |
| **Live HTTP/SSE (`BraidServe-MLX`, Qwen2.5-1.5B, N=3)** | Interactive Chat behind 8 Agents (TTFT) | `mlx_lm.server` 29.97 s mean (27.79 s p50) | **0.35 ± 0.21 s mean (0.23 s p50)** | **86.6× mean / 119.1× p50** |
| **Live HTTP/SSE (`BraidServe-MLX`, Qwen2.5-1.5B, N=3)** | 16-Agent 2,048-Token Shared-Prefix Burst | `mlx_lm.server` 55.94 s p50 | **9.64 s p50** | **5.80×** |
| **Live 3-Arm Self-Healing (Apple M1 Pro Metal)** | 16-Req Fuzzy-Footer Trace (Qwen2.5-1.5B / 3B) | Cold Static 36.5 s / 69.8 s | **12.1 s / 21.1 s** *(73–79% of Oracle)* | **3.03×–3.30× recovery** |
| **Rust Control Plane (`braidserve-core`, M1 Pro, 8T)** | Magazine Slab · Diffusion Bump · 1-User Bypass | Mutex / Heap / Mixed | **2,486 Mops/s · 0.42 µs · 4.3 ns** | **13.4×–61.4×** |
| **Coupled 6-Node MoE Roofline *(Modeled)*** | 64-User Fleet Throughput &amp; p50 TTFT | Superfluid v1 (476 tok/s, 6.90 s) | **2,692 tok/s · 0.18 s** *(84% of 3,203 ceiling)* | **5.65× / 38.1× *(modeled)*** |

![BraidServe Stepwise Optimization & Recursive Self-Healing Progression](paper/figures/fig6_step_progression.png)

## Universal 6-Vendor Hardware HAL (`hal.rs`)

| Hardware Family | Memory Model | Shape Mode | Native Fabric | Day-0 Path | Optional Native Upgrade |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Google TPU v5e/v6e** | Discrete HBM | Static Bucketed | ICI / DCN / RDMA | Portable Tier-0 | XLA-AOT Megakernel |
| **NVIDIA Blackwell / GB10** | Discrete / UMA | Dynamic Ragged | NVLink / NIXL RoCE | Portable Tier-0 | CUDA `.cubin` MPK + GDS |
| **AMD MI300X / Ryzen AI** | Discrete / UMA | Dynamic Ragged | xGMI / RoCEv2 | Portable Tier-0 | HIP `.hsaco` Megakernel |
| **Cerebras CS-3 (WSE-3)** | Wafer SRAM Stream | Static Bucketed | SwarmX / MemoryX | Portable Tier-0 | CSL Wafer-Streaming VM |
| **Apple Silicon (M1–M6)** | Unified Zero-Copy | Dynamic Ragged | TB5 RDMA (JACCL) | Portable Tier-0 | Metal `.metallib` + `IOSurface` |
| **AmpereOne / ARM64 CPU** | Unified NUMA | Dynamic Ragged | RoCEv2 / TCP | Portable Tier-0 | SVE/AVX-512 INT4 Kernel |

## Repository Layout

Each subsystem directory ships a focused `AGENTS.md` documenting local invariants and verification commands:

- `crates/braidserve-core/` — Verified 6-module Rust core (`allocator.rs`, `hal.rs`, `iep.rs`, `scheduler.rs`, `sim.rs`, `wal.rs`) + 31 concurrency, 6-vendor HAL, WAL, and adversarial tests (**100.00% LLVM line & function coverage**).
- `bench/` — Reproducible Apple M1 Pro Rust, live `mlx_lm.server` head-to-head, PyTorch MPS GPU, live multi-model recursive feedback E2E, and 6-node roofline scripts & verified JSON logs.
- `paper/` — Research manuscript ([braidserve_paper.pdf](paper/braidserve_paper.pdf), [index.html](paper/index.html), LaTeX/BibTeX source, vector SVG & matplotlib figure generators, and `claims.json`).
- `docs/` — Interactive GitHub Pages website ([index.html](docs/index.html)) and contributor documentation.
- `.github/workflows/` — Automated Rust CI (`ci.yml`) and GitHub Pages deployment (`pages.yml`).

## Quickstart

```bash
# Build release Rust control plane
make build

# Run all 31 concurrency, 6-vendor HAL, WAL & adversarial proofs
make test

# Run Rust allocator & scheduler microbenchmarks
make bench

# Generate LLVM source-based coverage data
make coverage

# Recompile figures and research paper PDF (requires tectonic & rsvg-convert)
make figures
make paper
```

## License

MIT License — Copyright (c) 2026 Keshav Singh. See [LICENSE](LICENSE).

---

## AI & Agentic Engineering Disclosure

BraidServe was architected by **Keshav Singh** and developed collaboratively with **Google Antigravity (Gemini)** using a verification-first multi-agent workflow:

- **Adversarial Architecture & Reduction Pruning**: Competing serving proposals were stress-tested for ABA races, RDMA write-after-free, decompression bombs, cross-tenant KV poisoning, and static-shape hardware incompatibilities, then pruned to an irreducible six-module core.
- **Empirical Hill-Climbing & Live Self-Healing Verification**: Live Apple M1 Pro Metal benchmarks against official `mlx_lm.server` (0.31.3) and multi-model fuzzy/mixed traces (`Qwen2.5-1.5B` & `Qwen2.5-3B`) validated every control-plane action—including transparently reporting negative speculative-draft results that motivate online A/B gating.
- **100% Automated Verification**: All 31 Rust proofs pass at **100.00% LLVM 23 line and function coverage** (1,090/1,090 lines, 110/110 functions), and every figure and claim in `paper/` traces directly to raw JSON logs in `bench/`.
