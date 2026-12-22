use braidserve_core::allocator::{BumpArena, SlabAllocator, ThreadMagazine};
use braidserve_core::hal::{
    commercial_hardware_catalog, AcceleratorBackend, AcceleratorVendor, PortableHardwareWorker,
};
use braidserve_core::iep::FabricPath;
use std::sync::{Arc, Barrier};
use std::thread;

#[test]
fn test_slab_global_cas_retries_on_alloc_and_free() {
    let slab = Arc::new(SlabAllocator::new(16, 64));
    let threads = 8;
    let iters = 20_000;
    let barrier = Arc::new(Barrier::new(threads));

    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let s = Arc::clone(&slab);
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            b.wait();
            for _ in 0..iters {
                if let Some(idx) = s.alloc_global() {
                    s.free_global(idx);
                }
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    let (allocs, frees, cas_retries, live) = slab.stats();
    assert_eq!(allocs, frees);
    assert_eq!(live, 0);
    assert_eq!(slab.global_free_len(), 16);
    assert!(
        cas_retries > 0,
        "expected CAS retries under 8-thread contention on 16-block pool"
    );
}

#[test]
fn test_thread_magazine_backup_swap_overflow_and_flush_retire() {
    // 1. ThreadMagazine::alloc swapping from non-empty backup when active is empty
    let slab = SlabAllocator::new(32, 128);
    assert_eq!(slab.num_blocks(), 32);
    assert_eq!(slab.block_size(), 128);

    let cap = 4;
    let mut mag = ThreadMagazine::new(&slab, cap);

    // Allocate 2*cap + 1 = 9 blocks from global
    let mut held = Vec::new();
    for _ in 0..(2 * cap + 1) {
        held.push(mag.alloc().expect("block should be available"));
    }

    // Free 6 blocks: first 4 fill `active`, next 2 fill `backup`
    for _ in 0..6 {
        mag.free_immediate(held.pop().unwrap());
    }
    // Drain `active` (4 pops)
    for _ in 0..4 {
        held.push(mag.alloc().unwrap());
    }
    // Next alloc() sees `active` empty and `backup` non-empty -> swaps `active` and `backup`!
    let swapped = mag.alloc().unwrap();
    held.push(swapped);
    // Pop remaining 1 from `active` (which came from `backup`)
    held.push(mag.alloc().unwrap());

    // 2. ThreadMagazine::free_immediate overflowing BOTH active and backup (2*cap + 1 frees)
    assert_eq!(held.len(), 2 * cap + 1);
    for b in held.drain(..) {
        mag.free_immediate(b);
    }
    // After 9 frees: active has 4, backup was flushed (4 returned to global) and now has 1.
    // Flush active + backup
    mag.flush_all();
    assert_eq!(slab.global_free_len(), 32);

    // 3. ThreadMagazine::flush_all draining non-empty retire_buckets
    let b1 = mag.alloc().unwrap();
    let b2 = mag.alloc().unwrap();
    mag.retire_deferred(b1);
    slab.advance_epoch();
    mag.retire_deferred(b2);
    // Immediately flush_all without reclaiming via reclaim_safe_epoch
    mag.flush_all();
    assert_eq!(slab.global_free_len(), 32);
    let (local_hits, global_refills) = mag.metrics();
    assert!(local_hits > 0);
    assert!(global_refills > 0);

    // 4. Exhaust global pool during refill and verify reclaim_safe_epoch paths
    let small_slab = SlabAllocator::new(6, 64);
    let mut m2 = ThreadMagazine::new(&small_slab, 4);
    let mut drained = Vec::new();
    while let Some(b) = m2.alloc() {
        drained.push(b);
    }
    assert_eq!(drained.len(), 6);
    assert!(m2.alloc().is_none());

    let r0 = drained.pop().unwrap();
    m2.retire_deferred(r0);
    assert_eq!(m2.reclaim_safe_epoch(), 0);
    small_slab.advance_epoch();
    assert_eq!(m2.reclaim_safe_epoch(), 0);
    small_slab.advance_epoch();
    assert_eq!(m2.reclaim_safe_epoch(), 1);
    for b in drained {
        m2.free_immediate(b);
    }
    m2.flush_all();
    assert_eq!(small_slab.global_free_len(), 6);
}

#[test]
fn test_bump_arena_concurrent_cas_retries() {
    let threads = 8;
    let iters_per_thread = 10_000;
    let arena = Arc::new(BumpArena::new(threads * iters_per_thread * 64));
    let barrier = Arc::new(Barrier::new(threads));

    let mut handles = Vec::with_capacity(threads);
    for _ in 0..threads {
        let a = Arc::clone(&arena);
        let b = Arc::clone(&barrier);
        handles.push(thread::spawn(move || {
            b.wait();
            let mut count = 0usize;
            for _ in 0..iters_per_thread {
                let off = a.alloc_aligned(64).expect("arena has enough capacity");
                assert_eq!(off % 64, 0);
                count += 1;
            }
            count
        }));
    }

    let total: usize = handles.into_iter().map(|h| h.join().unwrap()).sum();
    assert_eq!(total, threads * iters_per_thread);
    assert_eq!(arena.used_bytes(), threads * iters_per_thread * 64);
    assert!(arena.alloc_aligned(64).is_none());
    arena.reset();
    assert_eq!(arena.used_bytes(), 0);
    assert_eq!(arena.resets(), 1);
}

#[test]
fn test_hal_negotiate_transport_cross_vendor_roce_bridge_and_all_paths() {
    let catalog = commercial_hardware_catalog();
    assert_eq!(catalog.len(), 6);

    let mut nvidia = catalog
        .iter()
        .find(|c| c.vendor == AcceleratorVendor::NvidiaCuda)
        .unwrap()
        .clone();
    let amd = catalog
        .iter()
        .find(|c| c.vendor == AcceleratorVendor::AmdRocm)
        .unwrap()
        .clone();
    let ampere = catalog
        .iter()
        .find(|c| c.vendor == AcceleratorVendor::AmpereCpu)
        .unwrap()
        .clone();
    let metal = catalog
        .iter()
        .find(|c| c.vendor == AcceleratorVendor::AppleMetal)
        .unwrap()
        .clone();
    let tpu = catalog
        .iter()
        .find(|c| c.vendor == AcceleratorVendor::GoogleTpu)
        .unwrap()
        .clone();

    // Force differing native_fabric between two roce_capable vendors so
    // `self.native_fabric != peer.native_fabric` falls through to the RoCEv2 bridge branch!
    nvidia.native_fabric = FabricPath::ShmRingLocal;
    let (path, bw, lat) = nvidia.negotiate_transport(&amd);
    assert_eq!(path, FabricPath::Roce100GbNixl);
    assert!((bw - 11.2).abs() < 1e-9);
    assert!((lat - 0.012).abs() < 1e-9);

    let (path2, _, _) = nvidia.negotiate_transport(&ampere);
    assert_eq!(path2, FabricPath::Roce100GbNixl);

    // Same native_fabric branch
    let (same_path, _, _) = amd.negotiate_transport(&ampere);
    assert_eq!(same_path, FabricPath::Roce100GbNixl);

    // Non-roce_capable differing fabrics -> NoiseTcpFallback
    let (fallback_path, _, _) = metal.negotiate_transport(&tpu);
    assert_eq!(fallback_path, FabricPath::NoiseTcpFallback);

    // Exercise ridge_flops_per_byte, adapt_shape (in-bucket & overflow), and PortableHardwareWorker
    for caps in &catalog {
        let worker = PortableHardwareWorker::new(caps.clone(), 16);
        assert!(worker.caps().ridge_flops_per_byte() > 0.0);
        let _ = caps.adapt_shape(5, 300);
        let _ = caps.adapt_shape(512, 65536);
        assert_eq!(worker.execute_tick(4, 256, 8), Ok(4));
        assert_eq!(worker.execute_tick(4, 256, 17), Err("KvCacheFull"));
    }
}
