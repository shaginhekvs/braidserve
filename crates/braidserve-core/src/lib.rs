//! BraidServe Core: Reference implementation and formal verification suite for
//! Lock-Free Slab/Arena Allocators, ARIES WAL + Counter-Based PRNG,
//! Inference Execution Planner (IEP), and Unified AR + Non-AR Diffusion Scheduler.

pub mod allocator;
pub mod hal;
pub mod iep;
pub mod scheduler;
pub mod sim;
pub mod wal;
