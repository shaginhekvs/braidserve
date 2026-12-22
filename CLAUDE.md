# CLAUDE.md — BraidServe

Read [AGENTS.md](AGENTS.md) first for the full contributor guide, architecture invariants, and PR checklist. When editing a specific subsystem, also read its local `AGENTS.md` (`crates/braidserve-core/`, `bench/`, or `paper/`).

## Quick Commands

```bash
make build       # Build release Rust control plane
make test        # Run all 31 verification proofs
make bench       # Run Rust allocator & scheduler microbenchmarks
make coverage    # Generate LLVM coverage profile (100% line/fn target)
make paper       # Recompile paper/main.pdf and paper/braidserve_paper.pdf
```
