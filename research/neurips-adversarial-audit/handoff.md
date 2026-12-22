# Campaign Handoff: `neurips-adversarial-audit`

- **Status:** COMPLETED — **PASS (0 CRITICAL, 0 MAJOR)**
- **Stop Reason:** Stopping criterion satisfied after Round 2 independent confirmation + final mechanical cleanup.
- **Budget Used:** 2 full adversarial rounds (Round 1: 4 independent specialist NeurIPS reviewers; Round 2: 2 fresh independent confirmation reviewers) out of `max_trials = 4`.

## Major & Critical Fallacies Eliminated
1. **MoE Active-Weight Undercount & Multiplier Double-Counting (`bench/perf_model.py`, `paper/main.tex`):** Replaced arbitrary 10.2× scalars with exact MoE unique-expert occupancy $W_{\text{step}}(M) = W_{\text{shared}} + (1 - (1 - k/E)^M) W_{\text{experts}}$, documented Apple Silicon FP16 ALU TFLOPS, consistent decimal GB units, and coupled ablation (476 → 2,692 tok/s = **5.65×**, strictly below the **3,203 tok/s** MoE decode ceiling; algebraically proving Apple M1 Max degrades −12.1% at $\gamma=4$ where M3 Ultra gains +7.0%).
2. **Cached Migration vs. Live P→D Streaming & Eq. (1)/(3) Fixes:** Separated cached migration (`raw_fp8_ms`) from live P→D exposed handoff overhead; added $+ T_{\text{queue}}(j)$ to Eq. (1) RHS; conditioned Eq. (3) $G_{\text{avail}}$ on $T_{\text{uptime}}$; added collective latency $2 L t_{\text{AR}}(P)$ to single-stream TP Amdahl bound.
3. **Cryptographic Security, EBR, WAL & HAL Honesty (`crates/braidserve-core/`):** Upgraded `ClaimCheck` MAC to pure-Rust **RFC 2104 HMAC-SHA256** + constant-time equality + active-lease check; replaced modulo-3 EBR buckets with monotonic `(retire_epoch, idx)` queue; added **IEEE 802.3 CRC32** + delimiter sanitization to WAL; separated `TpuIci` & `CerebrasSwarmX` fabrics; made `DecisionTrace` zero-alloc `Copy`; reframed 31 tests honestly as automated invariant/concurrency tests (not mechanized formal proofs) and distinguished live Apple M1 Pro serving from HAL unit-tested vendor profiles.
4. **Empirical Benchmark Integrity (`bench/braidserve_feedback_e2e.py`, `paper/generate_figures.py`):** Removed invalid synthetic PyTorch MPS speculative/cascade loops; eliminated `dummy_chunk` and fixed pure post-TTFT decode A/B timing in the live Metal feedback benchmark; added a **Tuned Static Oracle** 3rd arm (3.03×–3.30× recovery from cold misconfiguration, reaching 73–79% of oracle parity); logged real per-request latencies for `fig6_step_progression` Panel (b); disclosed standalone Python `BraidServe-MLX` prototype status and full $N=3$ mean ± SD spread (`86.6× mean / 119.1× p50`).
5. **Citations, Provenance & Web Sync (`paper/references.bib`, `claims.json`, `docs/index.html`):** Added all missing foundational citations (SGLang/RadixAttention, NanoFlow, Speculative Decoding, EAGLE, Bonwick/Treiber/Fraser, DiT, MLPerf, MLX), fixed `cheng2025mpk` and `qin2025mooncake`, synced all paths in `claims.json`/`manifest.json`, and aligned `docs/index.html` and `README.md`.

## Verification Commands
```bash
cd /Users/keshavsingh/Documents/CodingStuff/braidserve
make test && make figures && make paper
```
