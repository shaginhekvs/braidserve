//! Lock-free, multi-threaded memory allocators for BraidServe.
//!
//! Two complementary zero-mutex hot-path allocators backed by daemon-owned
//! pre-registered memory slabs (pinned RDMA / Apple Silicon IOSurface):
//!
//! 1. `SlabAllocator`: Fixed-size block allocator for AR paged KV cache blocks,
//!    diffusion latent handles, and multimodal claim-check buffers.
//!    - Global lock-free Treiber stack with packed 64-bit `(gen: u32, idx: u32)`
//!      head pointer to prevent ABA races under arbitrary thread preemption.
//!    - Per-thread `ThreadMagazine` (active + backup local stacks) so steady-state
//!      alloc/free executes with ZERO atomics and ZERO mutexes.
//!    - 3-slot Epoch-Based Reclamation (`retire[epoch % 3]`) so blocks freed while
//!      referenced by async Metal command buffers or RDMA WRs are never reused
//!      before completion fences advance past their retirement epoch.
//!
//! 2. `BumpArena`: O(1) lock-free bump allocator for short-lived Non-AR Diffusion
//!    denoising step activations and multimodal encoder scratchpads. Reset in O(1)
//!    on command-buffer completion fence.

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

/// Sentinel index for an empty Treiber stack.
pub const NIL_IDX: u32 = u32::MAX;

/// Per-block lifecycle state (for strict linearizability auditing in tests).
pub const STATE_FREE: u32 = 0;
pub const STATE_LIVE: u32 = 1;
pub const STATE_RETIRING: u32 = 2;

#[inline(always)]
fn pack_head(gen: u32, idx: u32) -> u64 {
    ((gen as u64) << 32) | (idx as u64)
}

#[inline(always)]
fn unpack_head(packed: u64) -> (u32, u32) {
    ((packed >> 32) as u32, (packed & 0xFFFF_FFFF) as u32)
}

/// Global lock-free fixed-size slab allocator with ABA-safe generation tagging
/// and 3-epoch deferred reclamation for async GPU/RDMA fences.
pub struct SlabAllocator {
    num_blocks: usize,
    block_size: usize,
    /// Packed (gen: u32, head_idx: u32) lock-free free-list head.
    head: AtomicU64,
    /// Intrusive next-index array for free blocks (one u32 per block).
    next: Vec<AtomicU32>,
    /// Per-block atomic state for invariant verification (FREE / LIVE / RETIRING).
    states: Vec<AtomicU32>,
    /// Monotonic global epoch for async GPU/RDMA fence reclamation.
    global_epoch: AtomicU64,
    /// Telemetry counters.
    alloc_count: AtomicU64,
    free_count: AtomicU64,
    cas_retries: AtomicU64,
}

impl SlabAllocator {
    /// Creates a new pre-registered slab pool of `num_blocks` blocks of `block_size` bytes.
    pub fn new(num_blocks: usize, block_size: usize) -> Self {
        assert!(num_blocks > 0 && num_blocks < (NIL_IDX as usize));
        assert!(block_size >= 64 && block_size.is_power_of_two());

        let mut next = Vec::with_capacity(num_blocks);
        let mut states = Vec::with_capacity(num_blocks);
        for i in 0..num_blocks {
            let nxt = if i + 1 < num_blocks {
                (i + 1) as u32
            } else {
                NIL_IDX
            };
            next.push(AtomicU32::new(nxt));
            states.push(AtomicU32::new(STATE_FREE));
        }

        Self {
            num_blocks,
            block_size,
            head: AtomicU64::new(pack_head(0, 0)),
            next,
            states,
            global_epoch: AtomicU64::new(0),
            alloc_count: AtomicU64::new(0),
            free_count: AtomicU64::new(0),
            cas_retries: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    #[inline]
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    #[inline]
    pub fn current_epoch(&self) -> u64 {
        self.global_epoch.load(Ordering::Acquire)
    }

    /// Advances the global epoch once all active GPU/RDMA fences have completed.
    #[inline]
    pub fn advance_epoch(&self) -> u64 {
        self.global_epoch.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Pops one block from the global ABA-safe lock-free free-list.
    pub fn alloc_global(&self) -> Option<u32> {
        let mut cur = self.head.load(Ordering::Acquire);
        loop {
            let (gen, idx) = unpack_head(cur);
            if idx == NIL_IDX {
                return None;
            }
            let nxt = self.next[idx as usize].load(Ordering::Acquire);
            let desired = pack_head(gen.wrapping_add(1), nxt);
            match self.head.compare_exchange_weak(
                cur,
                desired,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    let prev = self.states[idx as usize]
                        .swap(STATE_LIVE, Ordering::AcqRel);
                    debug_assert_eq!(prev, STATE_FREE, "double-allocation detected");
                    self.alloc_count.fetch_add(1, Ordering::Relaxed);
                    return Some(idx);
                }
                Err(actual) => {
                    cur = actual;
                    self.cas_retries.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }

    /// Pushes one block back to the global ABA-safe lock-free free-list.
    /// Caller must guarantee no async GPU/RDMA fence still references `idx`.
    pub fn free_global(&self, idx: u32) {
        assert!((idx as usize) < self.num_blocks);
        let prev = self.states[idx as usize].swap(STATE_FREE, Ordering::AcqRel);
        debug_assert!(
            prev == STATE_LIVE || prev == STATE_RETIRING,
            "invalid double-free detected for block {idx}"
        );

        let mut cur = self.head.load(Ordering::Acquire);
        loop {
            let (gen, head_idx) = unpack_head(cur);
            self.next[idx as usize].store(head_idx, Ordering::Release);
            let desired = pack_head(gen.wrapping_add(1), idx);
            match self.head.compare_exchange_weak(
                cur,
                desired,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.free_count.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                Err(actual) => {
                    cur = actual;
                    self.cas_retries.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }

    /// Marks a block as RETIRING (awaiting GPU/RDMA fence epoch completion).
    pub fn mark_retiring(&self, idx: u32) {
        let prev = self.states[idx as usize].swap(STATE_RETIRING, Ordering::AcqRel);
        debug_assert_eq!(prev, STATE_LIVE, "retiring non-live block {idx}");
    }

    /// Returns `(allocs, frees, cas_retries, live_blocks)`.
    pub fn stats(&self) -> (u64, u64, u64, usize) {
        let live = self
            .states
            .iter()
            .filter(|s| s.load(Ordering::Acquire) != STATE_FREE)
            .count();
        (
            self.alloc_count.load(Ordering::Relaxed),
            self.free_count.load(Ordering::Relaxed),
            self.cas_retries.load(Ordering::Relaxed),
            live,
        )
    }

    /// Counts free blocks currently reachable from the global free-list head.
    pub fn global_free_len(&self) -> usize {
        let (_, mut idx) = unpack_head(self.head.load(Ordering::Acquire));
        let mut count = 0;
        while idx != NIL_IDX {
            count += 1;
            idx = self.next[idx as usize].load(Ordering::Acquire);
        }
        count
    }
}

/// Per-thread local magazine + monotonic Epoch-Based Reclamation queue.
/// Steady-state `alloc` / `free_immediate` executes with ZERO atomics & ZERO locks.
pub struct ThreadMagazine<'a> {
    global: &'a SlabAllocator,
    cap: usize,
    active: Vec<u32>,
    backup: Vec<u32>,
    retire_queue: Vec<(u64, u32)>,
    local_hits: u64,
    global_refills: u64,
}

impl<'a> ThreadMagazine<'a> {
    pub fn new(global: &'a SlabAllocator, cap: usize) -> Self {
        assert!(cap >= 4);
        Self {
            global,
            cap,
            active: Vec::with_capacity(cap),
            backup: Vec::with_capacity(cap),
            retire_queue: Vec::new(),
            local_hits: 0,
            global_refills: 0,
        }
    }

    /// Allocates a block: O(1) zero-atomic from local magazine, falling back to global depot.
    #[inline]
    pub fn alloc(&mut self) -> Option<u32> {
        if let Some(idx) = self.active.pop() {
            self.local_hits += 1;
            return Some(idx);
        }
        if !self.backup.is_empty() {
            std::mem::swap(&mut self.active, &mut self.backup);
            self.local_hits += 1;
            return self.active.pop();
        }
        // Refill up to half-capacity from global lock-free stack.
        let batch = (self.cap / 2).max(1);
        for _ in 0..batch {
            if let Some(idx) = self.global.alloc_global() {
                self.active.push(idx);
            } else {
                break;
            }
        }
        self.global_refills += 1;
        self.active.pop()
    }

    /// Immediately frees a block whose GPU/RDMA fence is already known complete.
    #[inline]
    pub fn free_immediate(&mut self, idx: u32) {
        if self.active.len() < self.cap {
            self.active.push(idx);
            self.local_hits += 1;
            return;
        }
        if self.backup.len() < self.cap {
            self.backup.push(idx);
            self.local_hits += 1;
            return;
        }
        // Flush backup magazine to global depot.
        while let Some(b) = self.backup.pop() {
            self.global.free_global(b);
        }
        self.backup.push(idx);
    }

    /// Retires a block still referenced by an in-flight GPU/RDMA fence with its exact epoch
    /// (eliminating modulo-3 epoch aliasing if reclamation is delayed across >3 epochs).
    #[inline]
    pub fn retire_deferred(&mut self, idx: u32) {
        self.global.mark_retiring(idx);
        let ep = self.global.current_epoch();
        self.retire_queue.push((ep, idx));
    }

    /// Reclaims blocks whose retirement epoch is at least 2 epochs behind `current_epoch`,
    /// guaranteeing all in-flight GPU/RDMA fences from that epoch have completed.
    pub fn reclaim_safe_epoch(&mut self) -> usize {
        let cur = self.global.current_epoch();
        if cur < 2 {
            return 0;
        }
        let safe_cutoff = cur - 2;
        let mut reclaimed = 0;
        let mut remaining = Vec::with_capacity(self.retire_queue.len());
        for (ep, idx) in self.retire_queue.drain(..) {
            if ep <= safe_cutoff {
                self.global.free_global(idx);
                reclaimed += 1;
            } else {
                remaining.push((ep, idx));
            }
        }
        self.retire_queue = remaining;
        reclaimed
    }

    /// Flushes all local magazine and retired blocks back to the global pool (used at quiescence).
    pub fn flush_all(&mut self) {
        while let Some(idx) = self.active.pop() {
            self.global.free_global(idx);
        }
        while let Some(idx) = self.backup.pop() {
            self.global.free_global(idx);
        }
        for (_, idx) in self.retire_queue.drain(..) {
            self.global.free_global(idx);
        }
    }

    pub fn metrics(&self) -> (u64, u64) {
        (self.local_hits, self.global_refills)
    }
}

/// O(1) lock-free Bump Arena for Non-AR Diffusion denoising steps and
/// multimodal encoder scratchpads. Double-buffered and reset in O(1) on fence.
pub struct BumpArena {
    capacity: usize,
    offset: AtomicUsize,
    resets: AtomicU64,
}

impl BumpArena {
    pub fn new(capacity: usize) -> Self {
        assert!(capacity >= 64);
        Self {
            capacity,
            offset: AtomicUsize::new(0),
            resets: AtomicU64::new(0),
        }
    }

    /// Allocates `size` bytes aligned to 64 bytes (cache-line / Metal buffer alignment).
    #[inline]
    pub fn alloc_aligned(&self, size: usize) -> Option<usize> {
        let aligned = (size + 63) & !63;
        let mut cur = self.offset.load(Ordering::Relaxed);
        loop {
            let next = cur.checked_add(aligned)?;
            if next > self.capacity {
                return None;
            }
            match self.offset.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(cur),
                Err(actual) => cur = actual,
            }
        }
    }

    /// O(1) reset invoked when the diffusion step's GPU command buffer fence signals.
    #[inline]
    pub fn reset(&self) {
        self.offset.store(0, Ordering::Release);
        self.resets.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn used_bytes(&self) -> usize {
        self.offset.load(Ordering::Acquire)
    }

    #[inline]
    pub fn resets(&self) -> u64 {
        self.resets.load(Ordering::Relaxed)
    }
}
