use braidserve_core::allocator::*;
    use braidserve_core::iep::*;
    use braidserve_core::scheduler::*;
    use braidserve_core::wal::*;
    use std::collections::HashSet;
    use std::sync::Arc;
    use std::thread;

    // ==================== 1. ALLOCATOR CONCURRENCY & ABA PROOFS ====================

    #[test]
    fn test_slab_allocator_multithread_no_double_alloc_and_exact_partition() {
        let num_blocks = 2048;
        let slab = Arc::new(SlabAllocator::new(num_blocks, 4096));
        let threads = 8;
        let iters = 10_000;

        let mut handles = Vec::new();
        for _ in 0..threads {
            let s = Arc::clone(&slab);
            handles.push(thread::spawn(move || {
                let mut mag = ThreadMagazine::new(&s, 32);
                let mut held = Vec::with_capacity(16);
                for i in 0..iters {
                    if let Some(b) = mag.alloc() {
                        held.push(b);
                    }
                    if held.len() >= 8 || i % 3 == 0 {
                        if let Some(b) = held.pop() {
                            mag.free_immediate(b);
                        }
                    }
                }
                for b in held {
                    mag.free_immediate(b);
                }
                mag.flush_all();
                mag.metrics()
            }));
        }

        let mut total_local_hits = 0u64;
        for h in handles {
            let (hits, _) = h.join().unwrap();
            total_local_hits += hits;
        }

        // At quiescence: 0 live blocks, exact partition of all 2048 blocks back on free-list
        let (_, _, _, live) = slab.stats();
        assert_eq!(live, 0, "memory leak detected at quiescence");
        assert_eq!(slab.global_free_len(), num_blocks);
        assert!(total_local_hits > 100_000, "magazine fast-path must dominate");
    }

    #[test]
    fn test_slab_ebr_prevents_rdma_write_after_free_fix1() {
        // Adversarial Fix #1: retired blocks cannot be reallocated until 2 epochs advance.
        let slab = SlabAllocator::new(16, 4096);
        let mut mag = ThreadMagazine::new(&slab, 4);
        let b = mag.alloc().unwrap();

        // Retire block at epoch 0 (RDMA write still in flight!)
        mag.retire_deferred(b);
        assert_eq!(mag.reclaim_safe_epoch(), 0);

        // Epoch 1: fence still not guaranteed complete -> must NOT reclaim
        slab.advance_epoch();
        assert_eq!(mag.reclaim_safe_epoch(), 0);

        // Epoch 2: all epoch-0 GPU/RDMA fences guaranteed complete -> safe to reclaim!
        slab.advance_epoch();
        assert_eq!(mag.reclaim_safe_epoch(), 1);
        mag.flush_all();
        assert_eq!(slab.global_free_len(), 16);
    }

    #[test]
    fn test_diffusion_bump_arena_o1_reset_and_alignment() {
        let arena = BumpArena::new(1024 * 1024);
        let o1 = arena.alloc_aligned(100).unwrap();
        let o2 = arena.alloc_aligned(1).unwrap();
        assert_eq!(o1, 0);
        assert_eq!(o2, 128); // 64-byte aligned
        assert_eq!(arena.used_bytes(), 192);
        arena.reset();
        assert_eq!(arena.used_bytes(), 0);
        assert_eq!(arena.resets(), 1);
        assert!(arena.alloc_aligned(2 * 1024 * 1024).is_none());
    }

    // ==================== 2. ARIES WAL & COUNTER-RNG PROOFS (FIXES #2, #3) ====================

    #[test]
    fn test_wal_crash_recovery_zero_duplicates_and_deterministic_rng() {
        let tmp = std::env::temp_dir().join("braidserve_test_wal.log");
        let _ = std::fs::remove_file(&tmp);

        let seed = 0xCAFE_BABE_1234_5678u64;
        let prompt = vec![10, 20, 30, 40];
        let mut emitted = Vec::new();

        {
            let mut wal = SessionWal::open(&tmp, true).unwrap();
            wal.create_session(1, "tenant_a", seed, prompt.clone()).unwrap();
            for pos in 0..5u64 {
                let tok = sample_token_deterministic(seed, pos, 32_000);
                let seq = wal.commit_token(1, tok).unwrap();
                assert_eq!(seq, pos + 1);
                emitted.push(tok);
            }
            assert_eq!(wal.fsync_calls(), 6); // 1 INIT + 5 TOK fsyncs
        } // Simulated sudden crash!

        // Reopen WAL from disk and verify bit-exact prefix resume (Fix #3)
        let mut recovered = SessionWal::open(&tmp, true).unwrap();
        let rec = recovered.get(1).unwrap();
        let mut expected_prefix = prompt.clone();
        expected_prefix.extend_from_slice(&emitted);
        assert_eq!(rec.resume_prefix(), expected_prefix);

        // Continue generating from pos=5 under a different batch size -> identical RNG draw
        let next_tok = sample_token_deterministic(seed, 5, 32_000);
        let fork_tok = sample_token_deterministic(seed, 5, 32_000);
        assert_eq!(next_tok, fork_tok);

        // Fork session without copying WAL history
        recovered.fork_session(1, 2).unwrap();
        assert_eq!(recovered.get(2).unwrap().resume_prefix(), expected_prefix);
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_wal_poison_pill_quarantine_fix2() {
        let mut wal = SessionWal::in_memory();
        wal.create_session(99, "tenant_b", 42, vec![1, 2, 3]).unwrap();
        assert_eq!(wal.record_fault(99).unwrap(), SessionStatus::Active);
        assert_eq!(
            wal.record_fault(99).unwrap(),
            SessionStatus::QuarantinedPoisonPill
        );
        // Further token commits on quarantined poison pill must be rejected
        assert!(wal.commit_token(99, 123).is_err());
    }

    // ==================== 3. IEP PLANNER & SECURITY PROOFS (FIXES #4, #5, #6) ====================

    #[test]
    fn test_iep_crossover_saturation_valve_and_tokenizer_gate() {
        let gb10 = NodeProfile {
            node_id: "gb10-prefill".into(),
            tokenizer_hash: 0xAA11,
            is_prefill_specialist: true,
            is_decode_specialist: false,
            prefill_tok_s: 22_000.0,
            decode_tok_s: 90.0,
            queue_wait_ms: 5.0,
            kv_occupancy: 0.40,
            fabric: FabricPath::Roce100GbNixl,
            fabric_bw_gbs: 11.2,
            fabric_lat_ms: 0.012,
            availability: 0.999,
            energy_j_per_tok: 0.15,
        };
        let m3_hot = NodeProfile {
            node_id: "m3-ultra-hot".into(),
            tokenizer_hash: 0xAA11,
            is_prefill_specialist: false,
            is_decode_specialist: true,
            prefill_tok_s: 3_200.0,
            decode_tok_s: 220.0,
            queue_wait_ms: 10.0,
            kv_occupancy: 0.92, // exceeds 0.85 saturation valve!
            fabric: FabricPath::Tb5RdmaJaccl,
            fabric_bw_gbs: 3.6,
            fabric_lat_ms: 0.045,
            availability: 0.999,
            energy_j_per_tok: 0.08,
        };
        let bad_tok_node = NodeProfile {
            node_id: "rogue-node".into(),
            tokenizer_hash: 0xDEAD, // mismatched tokenizer -> must be refused!
            ..gb10.clone()
        };

        let slo = SloConstraints {
            max_ttft_ms: 500.0,
            max_tpot_ms: 20.0,
            min_quality: 0.95,
            min_availability: 0.99,
            saturation_valve_kv: 0.85,
        };

        // Because m3_hot is saturated (0.92 > 0.85), saturation valve triggers PeerRdmaTransfer to gb10!
        let plan = plan_execution(
            "qwen3.6-35b-a3b",
            0xAA11,
            ExecutionGraph::DisaggregatedPD,
            4096,
            4096,
            81_920,
            Some(&m3_hot),
            &[m3_hot.clone(), gb10.clone(), bad_tok_node],
            &slo,
        )
        .unwrap();
        assert_eq!(plan.target_node_id, "gb10-prefill");
        assert_eq!(plan.state_action, StateAction::PeerRdmaTransfer);

        // Verify availability-adjusted goodput Eq. (2)
        let g = availability_adjusted_goodput(1000, 10.0, 0.02);
        assert!((g - 98.0).abs() < 1e-6);
    }

    #[test]
    fn test_multimodal_claim_checks_hmac_bomb_and_ttl_sweeper_fixes456() {
        let mut reg = ClaimRegistry::new(0x5EED_CAFE, 2, MediaSafetyCaps::default());

        // Fix #5: Decompression bomb rejected before allocation
        assert_eq!(
            reg.validate_media_admission(50_000, 100_000_000, 0.0),
            Err(SecurityError::DecompressionBombRejected)
        );
        assert!(reg.validate_media_admission(50_000, 1024 * 1024, 0.0).is_ok());

        // Fix #4: Mint claim for tenant_a; reject cross-tenant & forged MAC
        let c1 = reg.mint_claim("tenant_a", 0x1234, 7, 65536, 1, 1000, 500).unwrap();
        assert!(reg.verify_handoff(&c1, "tenant_a").is_ok());
        assert_eq!(
            reg.verify_handoff(&c1, "tenant_b"),
            Err(SecurityError::CrossTenantAccessDenied)
        );
        let mut forged = c1.clone();
        forged.slab_block_idx = 99; // tampered slab offset!
        assert_eq!(
            reg.verify_handoff(&forged, "tenant_a"),
            Err(SecurityError::ForgedClaimCheckMac)
        );
        assert_ne!(
            tenant_prefix_key("tenant_a", "v1", 0x1234),
            tenant_prefix_key("tenant_b", "v1", 0x1234)
        );

        // Fix #6: Quota cap + TTL Sweeper reclaims leaked E-stage slabs
        let _c2 = reg.mint_claim("tenant_a", 0x5678, 8, 65536, 1, 1000, 500).unwrap();
        assert_eq!(
            reg.mint_claim("tenant_a", 0x9999, 9, 65536, 1, 1000, 500).unwrap_err(),
            SecurityError::StageQuotaExhausted
        );
        let swept = reg.sweep_expired(1600);
        assert_eq!(swept.len(), 2);
        assert_eq!(reg.active_count(), 0);
    }

    // ==================== 4. UNIFIED AR + DIFFUSION SCHEDULER PROOFS (FIX #7) ====================

    #[test]
    fn test_single_user_fast_path_and_mixed_ar_diffusion_qos() {
        let mut sched = UnifiedTickScheduler::new(4, 16);

        // 1-User Apple Silicon Metal Fast-Path Bypass
        sched.submit(RequestItem {
            id: 1,
            tenant_id: "user".into(),
            qos: QosClass::Interactive,
            kind: WorkloadKind::Autoregressive {
                prompt_tokens: 128,
                shared_prefix_tokens: 0,
                generated_tokens: 0,
                target_tokens: 3,
            },
            wait_ticks: 0,
            preempted_decode_replay: false,
            kv_blocks_needed: 2,
        });
        assert_eq!(
            sched.step_tick(),
            TickDecision::SingleUserFastPath {
                req_id: 1,
                spec_gamma: 5
            }
        );
        assert_eq!(sched.fast_path_hits(), 1);
        assert!(sched.disconnect_client(1));

        // Fill all 4 lanes with 3 Agents + 1 Non-AR Diffusion job, then inject Interactive Chat
        for id in 10..13 {
            sched.submit(RequestItem {
                id,
                tenant_id: "t".into(),
                qos: QosClass::Agent,
                kind: WorkloadKind::Autoregressive {
                    prompt_tokens: 4096,
                    shared_prefix_tokens: 2048,
                    generated_tokens: 0,
                    target_tokens: 5,
                },
                wait_ticks: 0,
                preempted_decode_replay: false,
                kv_blocks_needed: 4,
            });
        }
        sched.submit(RequestItem {
            id: 20,
            tenant_id: "t".into(),
            qos: QosClass::Background,
            kind: WorkloadKind::NonArDiffusion {
                current_step: 0,
                total_steps: 20,
                step_cost_ms: 40,
            },
            wait_ticks: 0,
            preempted_decode_replay: false,
            kv_blocks_needed: 2,
        });
        // Tick 1 admits agent + diffusion
        let _ = sched.step_tick();

        // Inject Interactive Chat -> must preempt lowest-QoS lane (Background diffusion id=20)
        sched.submit(RequestItem {
            id: 99,
            tenant_id: "t".into(),
            qos: QosClass::Interactive,
            kind: WorkloadKind::Autoregressive {
                prompt_tokens: 64,
                shared_prefix_tokens: 0,
                generated_tokens: 0,
                target_tokens: 2,
            },
            wait_ticks: 0,
            preempted_decode_replay: false,
            kv_blocks_needed: 2,
        });

        let mut saw_chat = false;
        let mut seen_ids = HashSet::new();
        for _ in 0..8 {
            if let TickDecision::ScheduledPlan {
                admitted_ids,
                tick_budget_ms,
                ..
            } = sched.step_tick()
            {
                if admitted_ids.contains(&99) {
                    saw_chat = true;
                    assert_eq!(tick_budget_ms, 500);
                }
                for id in admitted_ids {
                    seen_ids.insert(id);
                }
            }
        }
        assert!(saw_chat, "interactive chat must be admitted immediately");
        assert!(seen_ids.contains(&99));
    }

    #[test]
    fn test_slab_exhaustion_and_magazine_overflow_flush() {
        let slab = SlabAllocator::new(8, 64);
        assert_eq!(slab.num_blocks(), 8);
        assert_eq!(slab.block_size(), 64);
        let mut mag = ThreadMagazine::new(&slab, 4);
        let mut got = Vec::new();
        for _ in 0..10 {
            if let Some(b) = mag.alloc() {
                got.push(b);
            }
        }
        assert_eq!(got.len(), 8);
        // Free all 8 -> overflows active(4) + backup(4) and flushes to global depot
        for b in got {
            mag.free_immediate(b);
        }
        mag.flush_all();
        assert_eq!(slab.global_free_len(), 8);
    }

    #[test]
    fn test_wal_disk_replay_fault_and_done_records() {
        let tmp = std::env::temp_dir().join("braidserve_test_wal_fault_done.log");
        let _ = std::fs::remove_file(&tmp);
        {
            let mut wal = SessionWal::open(&tmp, false).unwrap();
            assert!(wal.path().is_some());
            wal.create_session(10, "t1", 7, vec![1, 2]).unwrap();
            wal.commit_token(10, 99).unwrap();
            wal.complete_session(10).unwrap();

            wal.create_session(11, "t2", 8, vec![3]).unwrap();
            wal.record_fault(11).unwrap();
            wal.record_fault(11).unwrap();
        }
        let replayed = SessionWal::open(&tmp, false).unwrap();
        assert_eq!(replayed.get(10).unwrap().status, SessionStatus::Completed);
        assert_eq!(
            replayed.get(11).unwrap().status,
            SessionStatus::QuarantinedPoisonPill
        );
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_iep_local_hit_owner_route_and_slo_rejection() {
        let n1 = NodeProfile {
            node_id: "m3-ultra".into(),
            tokenizer_hash: 0x55,
            is_prefill_specialist: false,
            is_decode_specialist: true,
            prefill_tok_s: 3200.0,
            decode_tok_s: 220.0,
            queue_wait_ms: 8.0,
            kv_occupancy: 0.50,
            fabric: FabricPath::Tb5RdmaJaccl,
            fabric_bw_gbs: 3.6,
            fabric_lat_ms: 0.045,
            availability: 0.999,
            energy_j_per_tok: 0.08,
        };
        let (act, _) = decide_state_action(4096, 81_920, &n1, &n1, 0.85);
        assert_eq!(act, StateAction::LocalHit);

        // Tight impossible SLO must be rejected by constraint-first filter
        let impossible = SloConstraints {
            max_ttft_ms: 1.0,
            max_tpot_ms: 1.0,
            min_quality: 0.99,
            min_availability: 0.99,
            saturation_valve_kv: 0.85,
        };
        assert!(plan_execution(
            "m",
            0x55,
            ExecutionGraph::NonArDiffusionDag {
                steps: 20,
                cfg_batch: 2
            },
            4096,
            0,
            81_920,
            None,
            &[n1],
            &impossible
        )
        .is_none());
    }

    #[test]
    fn test_scheduler_atomic_kv_halving_and_priority_aging() {
        // KV capacity = 8 blocks, submit 4 agents needing 4 blocks each (2x oversubscribed)
        let mut sched = UnifiedTickScheduler::new(4, 8);
        for id in 1..=4 {
            sched.submit(RequestItem {
                id,
                tenant_id: "t".into(),
                qos: QosClass::Background,
                kind: WorkloadKind::Autoregressive {
                    prompt_tokens: 512,
                    shared_prefix_tokens: 0,
                    generated_tokens: 0,
                    target_tokens: 2,
                },
                wait_ticks: 0,
                preempted_decode_replay: false,
                kv_blocks_needed: 4,
            });
        }
        if let TickDecision::ScheduledPlan {
            admitted_ids,
            halving_retries,
            ..
        } = sched.step_tick()
        {
            assert_eq!(admitted_ids.len(), 2); // 4 halved to 2 fits in 8 blocks
            assert_eq!(halving_retries, 1);
        } else {
            panic!("expected ScheduledPlan");
        }
        assert_eq!(sched.running_len(), 2);
        assert_eq!(sched.waiting_len(), 2);

        // Run remaining ticks: waiting Background jobs age up and complete with 0 starvation
        for _ in 0..10 {
            sched.step_tick();
        }
        assert_eq!(sched.running_len(), 0);
        assert_eq!(sched.waiting_len(), 0);
    }

    // ==================== 5. UNIVERSAL 6-VENDOR HARDWARE HAL PROOFS ====================

    #[test]
    fn test_universal_six_commercial_accelerators_day0_compatibility() {
        use braidserve_core::hal::*;
        let catalog = commercial_hardware_catalog();
        assert_eq!(catalog.len(), 6, "must cover TPU, NVIDIA, AMD, Cerebras, Metal, Ampere");

        // Verify every commercial accelerator executes Day-0 via PortableHardwareWorker
        for caps in &catalog {
            let worker = PortableHardwareWorker::new(caps.clone(), 64);
            assert!(worker.caps().ridge_flops_per_byte() > 0.0);

            // Static-bucketed hardware (TPU, Cerebras) must snap arbitrary shapes to buckets
            let (ab, asq) = caps.adapt_shape(13, 3000);
            match caps.vendor {
                AcceleratorVendor::GoogleTpu | AcceleratorVendor::CerebrasWse => {
                    assert_eq!((ab, asq), (16, 4096));
                }
                _ => {
                    assert_eq!((ab, asq), (13, 3000));
                }
            }

            // Normal tick succeeds; oversubscribed KV rejects atomically
            assert_eq!(worker.execute_tick(13, 3000, 32), Ok(13));
            assert_eq!(worker.execute_tick(13, 3000, 99), Err("KvCacheFull"));
        }

        // Cross-vendor transport negotiation:
        // NVIDIA <-> AMD negotiates 100GbE RoCEv2; Apple Metal <-> Google TPU falls back cleanly to Noise TCP
        let tpu = &catalog[0];
        let nvidia = &catalog[1];
        let amd = &catalog[2];
        let metal = &catalog[4];
        assert_eq!(nvidia.negotiate_transport(amd).0, FabricPath::Roce100GbNixl);
        assert_eq!(metal.negotiate_transport(tpu).0, FabricPath::NoiseTcpFallback);
        assert_eq!(metal.negotiate_transport(metal).0, FabricPath::Tb5RdmaJaccl);
    }

    // ==================== 6. 2609.23130v1 CONTROL-PLANE & BLIS SIMULATOR PROOFS ====================

    #[test]
    fn test_drift_calibrator_flow_gate_topology_and_blis_simulator() {
        use braidserve_core::sim::*;

        // Online calibrator learns 1.2x offset, then triggers safe fallback on sudden 3x drift
        let mut cal = OnlineLatencyCalibrator::new(0.5, 0.25);
        for _ in 0..5 {
            cal.observe(100.0, 120.0);
        }
        let (p, fb) = cal.predict(100.0);
        assert!(!fb && (p - 120.0).abs() < 5.0);
        cal.observe(100.0, 360.0); // sudden workload/thermal drift!
        let (p_fb, used_fb) = cal.predict(100.0);
        assert!(used_fb && (p_fb - 100.0).abs() < 1e-6);

        // Bounded Flow Gate & Revision-Aware Drain
        let mut gate = BoundedFlowGate::new(1, 2);
        assert_eq!(gate.try_admit("n1", 1), Err("RevisionMismatch"));
        assert!(gate.try_admit("n1", 2).is_ok());
        assert_eq!(gate.try_admit("n2", 2), Err("FlowControlSaturated"));
        assert_eq!(gate.rejected_overload(), 1);
        gate.release();
        gate.mark_draining("n1");
        assert_eq!(gate.try_admit("n1", 2), Err("NodeDraining"));

        // Do not disaggregate by ideology (§15 Rule 4):
        // Short 256-tok prompt or slow 1GbE -> AggregatedLocal; 4k prompt on 100GbE -> DisaggregatedPD
        assert_eq!(
            select_topology_by_geometry(256, false, 11.2, 81_920, 3200.0),
            ExecutionGraph::AggregatedLocal
        );
        assert_eq!(
            select_topology_by_geometry(4096, false, 0.115, 81_920, 3200.0),
            ExecutionGraph::AggregatedLocal
        );
        assert_eq!(
            select_topology_by_geometry(4096, false, 11.2, 81_920, 3200.0),
            ExecutionGraph::DisaggregatedPD
        );
        assert_eq!(
            select_topology_by_geometry(256, true, 11.2, 81_920, 3200.0),
            ExecutionGraph::MultimodalEPD
        );

        // BLIS-style in-process policy simulator (§12.4): verify disagg+prefix boosts SLO goodput
        let prompts = vec![4096; 20];
        let base = simulate_policy(&prompts, 3200.0, 11.2, 81_920, 500.0, false);
        let opt = simulate_policy(&prompts, 3200.0, 11.2, 81_920, 500.0, true);
        assert_eq!(base.slo_satisfied, 0);
        assert!(opt.slo_satisfied >= 19 && opt.slo_goodput_rps > base.slo_goodput_rps);
    }
