//! Real hardware microbenchmarks for BraidServe Core on the host machine (Apple M1 Pro).
//! Outputs JSON metrics for direct ingestion into our research paper charts & provenance ledger.

use braidserve_core::allocator::{BumpArena, SlabAllocator, ThreadMagazine};
use braidserve_core::scheduler::{QosClass, RequestItem, UnifiedTickScheduler, WorkloadKind};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

fn bench_mutex_allocator(threads: usize, ops_per_thread: usize) -> f64 {
    let pool: Arc<Mutex<Vec<u32>>> = Arc::new(Mutex::new((0..4096u32).collect()));
    let t0 = Instant::now();
    let mut handles = Vec::new();
    for _ in 0..threads {
        let p = Arc::clone(&pool);
        handles.push(thread::spawn(move || {
            for _ in 0..ops_per_thread {
                let b = p.lock().unwrap().pop().unwrap();
                std::hint::black_box(b);
                p.lock().unwrap().push(b);
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let dt = t0.elapsed().as_secs_f64();
    (threads * ops_per_thread * 2) as f64 / dt / 1e6 // Mops/s
}

fn bench_braidserve_slab_allocator(threads: usize, ops_per_thread: usize) -> f64 {
    let slab = Arc::new(SlabAllocator::new(4096, 4096));
    let t0 = Instant::now();
    let mut handles = Vec::new();
    for _ in 0..threads {
        let s = Arc::clone(&slab);
        handles.push(thread::spawn(move || {
            let mut mag = ThreadMagazine::new(&s, 64);
            for _ in 0..ops_per_thread {
                let b = mag.alloc().unwrap();
                std::hint::black_box(b);
                mag.free_immediate(b);
            }
            mag.flush_all();
        }));
    }
    for h in handles {
        h.join().unwrap();
    }
    let dt = t0.elapsed().as_secs_f64();
    (threads * ops_per_thread * 2) as f64 / dt / 1e6 // Mops/s
}

fn bench_diffusion_bump_vs_heap(steps: usize, allocs_per_step: usize) -> (f64, f64) {
    // 1. Heap Vec allocations per diffusion step
    let t0 = Instant::now();
    for _ in 0..steps {
        let mut bufs: Vec<Vec<u8>> = Vec::with_capacity(allocs_per_step);
        for _ in 0..allocs_per_step {
            let v = vec![0u8; 4096];
            std::hint::black_box(&v);
            bufs.push(v);
        }
        drop(bufs);
    }
    let heap_us = t0.elapsed().as_secs_f64() * 1e6 / steps as f64;

    // 2. BraidServe O(1) BumpArena per diffusion step
    let arena = BumpArena::new(4 * 1024 * 1024);
    let t1 = Instant::now();
    for _ in 0..steps {
        for _ in 0..allocs_per_step {
            let off = arena.alloc_aligned(4096).unwrap();
            std::hint::black_box(off);
        }
        arena.reset();
    }
    let arena_us = t1.elapsed().as_secs_f64() * 1e6 / steps as f64;
    (heap_us, arena_us)
}

fn bench_scheduler_fast_path_vs_full(ticks: usize) -> (f64, f64) {
    // 1-user fast-path bypass
    let mut s_fast = UnifiedTickScheduler::new(8, 256);
    s_fast.submit(RequestItem {
        id: 1,
        tenant_id: "u".into(),
        qos: QosClass::Interactive,
        kind: WorkloadKind::Autoregressive {
            prompt_tokens: 128,
            shared_prefix_tokens: 0,
            generated_tokens: 0,
            target_tokens: ticks + 10,
        },
        wait_ticks: 0,
        preempted_decode_replay: false,
        kv_blocks_needed: 4,
    });
    let t0 = Instant::now();
    for _ in 0..ticks {
        std::hint::black_box(s_fast.step_tick());
    }
    let fast_ns = t0.elapsed().as_secs_f64() * 1e9 / ticks as f64;

    // 8-agent + 1-chat + 1-diffusion full scheduler tick
    let mut s_full = UnifiedTickScheduler::new(8, 256);
    for id in 1..=8 {
        s_full.submit(RequestItem {
            id,
            tenant_id: "t".into(),
            qos: QosClass::Agent,
            kind: WorkloadKind::Autoregressive {
                prompt_tokens: 4096,
                shared_prefix_tokens: 2048,
                generated_tokens: 0,
                target_tokens: ticks + 10,
            },
            wait_ticks: 0,
            preempted_decode_replay: false,
            kv_blocks_needed: 16,
        });
    }
    s_full.submit(RequestItem {
        id: 99,
        tenant_id: "t".into(),
        qos: QosClass::Background,
        kind: WorkloadKind::NonArDiffusion {
            current_step: 0,
            total_steps: (ticks + 10) as u32,
            step_cost_ms: 40,
        },
        wait_ticks: 0,
        preempted_decode_replay: false,
        kv_blocks_needed: 8,
    });
    let t1 = Instant::now();
    for _ in 0..ticks {
        std::hint::black_box(s_full.step_tick());
    }
    let full_ns = t1.elapsed().as_secs_f64() * 1e9 / ticks as f64;
    (fast_ns, full_ns)
}

fn main() {
    let ops = 250_000;
    let thread_counts = [1, 2, 4, 8];
    let mut alloc_rows = Vec::new();
    for &t in &thread_counts {
        let m_mops = bench_mutex_allocator(t, ops);
        let s_mops = bench_braidserve_slab_allocator(t, ops);
        alloc_rows.push(format!(
            "    {{\"threads\": {}, \"mutex_mops\": {:.2}, \"braidserve_slab_mops\": {:.2}, \"speedup\": {:.2}}}",
            t, m_mops, s_mops, s_mops / m_mops
        ));
    }

    let (heap_us, arena_us) = bench_diffusion_bump_vs_heap(5_000, 64);
    let (fast_ns, full_ns) = bench_scheduler_fast_path_vs_full(50_000);

    println!("{{");
    println!("  \"allocator_scaling\": [\n{}\n  ],", alloc_rows.join(",\n"));
    println!(
        "  \"diffusion_step_alloc\": {{\"heap_us\": {:.3}, \"bump_arena_us\": {:.3}, \"speedup\": {:.1}}},",
        heap_us, arena_us, heap_us / arena_us
    );
    println!(
        "  \"scheduler_tick_ns\": {{\"single_user_fast_path_ns\": {:.1}, \"mixed_9req_ar_diff_ns\": {:.1}, \"fast_path_speedup\": {:.1}}}",
        fast_ns, full_ns, full_ns / fast_ns
    );
    println!("}}");
}
