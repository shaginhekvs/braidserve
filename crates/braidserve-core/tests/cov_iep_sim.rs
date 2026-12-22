use braidserve_core::iep::{
    availability_adjusted_goodput, decide_state_action, plan_execution, tenant_prefix_key,
    ClaimRegistry, ExecutionGraph, FabricPath, MediaSafetyCaps, NodeProfile, SecurityError,
    SloConstraints, StateAction,
};
use braidserve_core::sim::{
    select_topology_by_geometry, simulate_policy, BoundedFlowGate, DecisionTrace,
    OnlineLatencyCalibrator,
};

fn make_node(
    id: &str,
    prefill_tok_s: f64,
    decode_tok_s: f64,
    queue_wait_ms: f64,
    kv_occupancy: f64,
    fabric: FabricPath,
    fabric_bw_gbs: f64,
    availability: f64,
) -> NodeProfile {
    NodeProfile {
        node_id: id.to_string(),
        tokenizer_hash: 0xAA11,
        is_prefill_specialist: prefill_tok_s > 10_000.0,
        is_decode_specialist: decode_tok_s > 150.0,
        prefill_tok_s,
        decode_tok_s,
        queue_wait_ms,
        kv_occupancy,
        fabric,
        fabric_bw_gbs,
        fabric_lat_ms: 0.05,
        availability,
        energy_j_per_tok: 0.10,
    }
}

#[test]
fn cov_iep_decide_state_action_all_branches() {
    let owner_cool = make_node(
        "owner-cool",
        4_000.0,
        200.0,
        2.0,
        0.40,
        FabricPath::Tb5RdmaJaccl,
        3.6,
        0.999,
    );
    let cand_busy = make_node(
        "cand-busy",
        4_000.0,
        200.0,
        50.0,
        0.30,
        FabricPath::Roce100GbNixl,
        11.2,
        0.999,
    );

    // LocalHit: owner == candidate and below saturation valve
    let (act_local, cost_local) =
        decide_state_action(4096, 81_920, &owner_cool, &owner_cool, 0.85);
    assert_eq!(act_local, StateAction::LocalHit);
    assert!((cost_local - 2.0).abs() < 1e-9);

    // OwnerRoute: owner != candidate, owner kv_occupancy < saturation_valve_kv,
    // and owner queue_wait_ms (2 ms) < transfer_total and recompute_total (> 50 ms)
    let (act_owner, cost_owner) =
        decide_state_action(4096, 81_920, &owner_cool, &cand_busy, 0.85);
    assert_eq!(act_owner, StateAction::OwnerRoute);
    assert!((cost_owner - 2.0).abs() < 1e-9);

    // Saturated owner: triggers escape valve (owner_total = INFINITY)
    let owner_hot = make_node(
        "owner-hot",
        4_000.0,
        200.0,
        2.0,
        0.95,
        FabricPath::Tb5RdmaJaccl,
        3.6,
        0.999,
    );

    // PeerRdmaTransfer: fast fabric where transfer_total < recompute_total
    let cand_fast_fabric = make_node(
        "cand-fast-rdma",
        4_000.0,
        200.0,
        5.0,
        0.30,
        FabricPath::Roce100GbNixl,
        11.2,
        0.999,
    );
    let (act_rdma, cost_rdma) =
        decide_state_action(4096, 81_920, &owner_hot, &cand_fast_fabric, 0.85);
    assert_eq!(act_rdma, StateAction::PeerRdmaTransfer);
    assert!(cost_rdma > 5.0);

    // Recompute: candidate on slow 0.1 GB/s fabric where transfer_total >= recompute_total
    // and owner is saturated
    let cand_slow_fabric = make_node(
        "cand-slow-tcp",
        20_000.0,
        200.0,
        5.0,
        0.30,
        FabricPath::NoiseTcpFallback,
        0.1,
        0.999,
    );
    let (act_recompute, cost_recompute) =
        decide_state_action(4096, 81_920, &owner_hot, &cand_slow_fabric, 0.85);
    assert_eq!(act_recompute, StateAction::Recompute);
    let expected_recompute = (4096.0 / 20_000.0) * 1000.0 + 5.0;
    assert!((cost_recompute - expected_recompute).abs() < 1e-6);
}

#[test]
fn cov_iep_plan_execution_filters_cache_owner_none_and_best_replacement() {
    let slo = SloConstraints {
        max_ttft_ms: 1000.0,
        max_tpot_ms: 20.0,
        min_quality: 0.95,
        min_availability: 0.99,
        saturation_valve_kv: 0.85,
    };

    // Node with wrong tokenizer hash -> skipped
    let mut wrong_tok = make_node(
        "wrong-tok",
        20_000.0,
        200.0,
        1.0,
        0.20,
        FabricPath::ShmRingLocal,
        100.0,
        0.999,
    );
    wrong_tok.tokenizer_hash = 0xDEAD;

    // Node with availability < slo.min_availability -> skipped
    let low_avail = make_node(
        "low-avail",
        20_000.0,
        200.0,
        1.0,
        0.20,
        FabricPath::Roce100GbNixl,
        11.2,
        0.90,
    );

    // 1st feasible node: moderate objective score
    let node_med = make_node(
        "node-med",
        8_000.0,
        120.0,
        25.0,
        0.30,
        FabricPath::Roce100GbNixl,
        11.2,
        0.995,
    );

    // 2nd feasible node: strictly lower objective_score than 1st (replaces best)
    let node_best = make_node(
        "node-best",
        40_000.0,
        250.0,
        2.0,
        0.20,
        FabricPath::ShmRingLocal,
        100.0,
        0.9999,
    );

    // 3rd feasible node: higher objective_score than 2nd (keeps best; covers false arm of map_or)
    let node_worse = make_node(
        "node-worse",
        5_000.0,
        80.0,
        40.0,
        0.40,
        FabricPath::NoiseTcpFallback,
        0.5,
        0.991,
    );

    // cached_prefix_tokens > 0 with cache_owner: None
    let plan = plan_execution(
        "qwen3.6-35b-a3b",
        0xAA11,
        ExecutionGraph::AggregatedLocal,
        2048,
        1024,
        81_920,
        None,
        &[
            wrong_tok,
            low_avail,
            node_med.clone(),
            node_best.clone(),
            node_worse.clone(),
        ],
        &slo,
    )
    .expect("should select node-best");

    assert_eq!(plan.target_node_id, "node-best");
    assert_eq!(plan.state_action, StateAction::Recompute);
    assert_eq!(plan.graph, ExecutionGraph::AggregatedLocal);
    assert_eq!(plan.fabric, FabricPath::ShmRingLocal);
    assert!(plan.objective_score > 0.0);

    // Also exercise cached_prefix_tokens == 0 and availability_adjusted_goodput
    let plan_no_cache = plan_execution(
        "qwen3.6-35b-a3b",
        0xAA11,
        ExecutionGraph::DisaggregatedPD,
        512,
        0,
        81_920,
        None,
        &[node_best],
        &slo,
    )
    .expect("should select plan with 0 cached tokens");
    assert_eq!(plan_no_cache.state_action, StateAction::Recompute);

    let g = availability_adjusted_goodput(500, 10.0, 0.05);
    assert!((g - 47.5).abs() < 1e-9);
}

#[test]
fn cov_iep_claim_registry_release_and_partial_sweep() {
    let mut reg = ClaimRegistry::new(0x1234_5678, 4, MediaSafetyCaps::default());

    // Media safety bounds: test byte, pixel, and audio rejections plus valid admission
    assert_eq!(
        reg.validate_media_admission(32 * 1024 * 1024, 100, 0.0),
        Err(SecurityError::DecompressionBombRejected)
    );
    assert_eq!(
        reg.validate_media_admission(1024, 50_000_000, 0.0),
        Err(SecurityError::DecompressionBombRejected)
    );
    assert_eq!(
        reg.validate_media_admission(1024, 100, 999.0),
        Err(SecurityError::DecompressionBombRejected)
    );
    assert!(reg.validate_media_admission(1024, 100, 10.0).is_ok());

    // Mint three claims with staggered TTLs
    let c1 = reg
        .mint_claim("tenant_a", 0x1111, 10, 4096, 1, 1000, 200) // expires 1200
        .unwrap();
    let c2 = reg
        .mint_claim("tenant_a", 0x2222, 20, 4096, 1, 1000, 500) // expires 1500
        .unwrap();
    let c3 = reg
        .mint_claim("tenant_b", 0x3333, 30, 4096, 1, 1000, 2000) // expires 3000
        .unwrap();
    assert_eq!(reg.active_count(), 3);

    // release() returning Some(block) and then None for the same / unknown id
    assert_eq!(reg.release(c1.claim_id), Some(10));
    assert_eq!(reg.release(c1.claim_id), None);
    assert_eq!(reg.release(999_999), None);
    assert_eq!(reg.active_count(), 2);

    // Verify handoff checks
    assert!(reg.verify_handoff(&c2, "tenant_a").is_ok());
    assert_eq!(
        reg.verify_handoff(&c3, "tenant_a"),
        Err(SecurityError::CrossTenantAccessDenied)
    );
    let mut bad = c2.clone();
    bad.mac ^= 1;
    assert_eq!(
        reg.verify_handoff(&bad, "tenant_a"),
        Err(SecurityError::ForgedClaimCheckMac)
    );
    assert_eq!(
        tenant_prefix_key("t1", "v2", 0xAB),
        "t1::v2::00000000000000ab"
    );

    // sweep_expired at now_ms = 1600: c2 (expires 1500) IS expired, c3 (expires 3000) is NOT expired
    let freed = reg.sweep_expired(1600);
    assert_eq!(freed, vec![20]);
    assert_eq!(reg.active_count(), 1);

    // sweep_expired at now_ms = 3000: c3 now expires
    let freed2 = reg.sweep_expired(3000);
    assert_eq!(freed2, vec![30]);
    assert_eq!(reg.active_count(), 0);
}

#[test]
fn cov_sim_calibrator_flow_gate_simulator_and_decision_trace() {
    // OnlineLatencyCalibrator: roofline_ms <= 0.0 early return + is_drifted false & true
    let mut cal = OnlineLatencyCalibrator::new(0.5, 0.25);
    assert!(!cal.is_drifted());
    cal.observe(0.0, 10.0);
    cal.observe(-5.0, 10.0);
    assert!(!cal.is_drifted());

    // Cold-start predict (< 3 observations)
    let (p0, fb0) = cal.predict(100.0);
    assert!((p0 - 100.0).abs() < 1e-9 && !fb0);

    // Stable calibration: 4 observations at 1.2x roofline -> not drifted
    for _ in 0..4 {
        cal.observe(100.0, 120.0);
    }
    assert!(!cal.is_drifted());
    let (p_warm, fb_warm) = cal.predict(100.0);
    assert!(!fb_warm && (p_warm - 120.0).abs() < 1.0);

    // Sudden drift -> is_drifted() becomes true and predict falls back to roofline
    cal.observe(100.0, 400.0);
    assert!(cal.is_drifted());
    let (p_drift, fb_drift) = cal.predict(100.0);
    assert!(fb_drift && (p_drift - 100.0).abs() < 1e-9);

    // BoundedFlowGate: mark_draining called twice with same node_id (no duplicate push)
    let mut gate = BoundedFlowGate::new(2, 5);
    gate.mark_draining("node-a");
    gate.mark_draining("node-a"); // duplicate call: must not duplicate
    gate.mark_draining("node-b");
    assert_eq!(gate.try_admit("node-a", 5), Err("NodeDraining"));
    assert_eq!(gate.try_admit("node-c", 4), Err("RevisionMismatch"));
    assert!(gate.try_admit("node-c", 5).is_ok());
    assert!(gate.try_admit("node-c", 5).is_ok());
    assert_eq!(gate.try_admit("node-c", 5), Err("FlowControlSaturated"));
    assert_eq!(gate.rejected_overload(), 1);
    gate.release();

    // select_topology_by_geometry
    assert_eq!(
        select_topology_by_geometry(512, true, 10.0, 81_920, 4_000.0),
        ExecutionGraph::MultimodalEPD
    );
    assert_eq!(
        select_topology_by_geometry(4096, false, 11.2, 81_920, 3_200.0),
        ExecutionGraph::DisaggregatedPD
    );
    assert_eq!(
        select_topology_by_geometry(256, false, 11.2, 81_920, 3_200.0),
        ExecutionGraph::AggregatedLocal
    );

    // simulate_policy with empty slice &[] -> hits 0.0 branch for total_time_s == 0.0
    let empty_out = simulate_policy(&[], 3200.0, 11.2, 81_920, 500.0, true);
    assert_eq!(empty_out.total_requests, 0);
    assert_eq!(empty_out.slo_satisfied, 0);
    assert_eq!(empty_out.slo_goodput_rps, 0.0);
    assert_eq!(empty_out.p90_ttft_ms, 0.0);

    // simulate_policy non-empty (both cached & uncached)
    let out_cached = simulate_policy(&[2048, 2048, 2048], 4000.0, 11.2, 81_920, 300.0, true);
    assert_eq!(out_cached.total_requests, 3);
    assert!(out_cached.slo_goodput_rps > 0.0);
    let out_plain = simulate_policy(&[2048, 2048], 4000.0, 11.2, 81_920, 300.0, false);
    assert_eq!(out_plain.total_requests, 2);

    // Construct DecisionTrace and read all fields so no dead-code warnings occur
    let trace = DecisionTrace {
        request_id: 42,
        chosen_node: "node-c".to_string(),
        chosen_graph: ExecutionGraph::DisaggregatedPD,
        state_action: StateAction::PeerRdmaTransfer,
        fabric: FabricPath::Roce100GbNixl,
        flow_control_wait_ms: 1.5,
        predicted_ttft_ms: p_drift,
        rollout_revision: 5,
        used_drift_fallback: fb_drift,
    };
    let trace_clone = trace.clone();
    assert_eq!(trace_clone.request_id, 42);
    assert_eq!(trace_clone.chosen_node, "node-c");
    assert_eq!(trace_clone.chosen_graph, ExecutionGraph::DisaggregatedPD);
    assert_eq!(trace_clone.state_action, StateAction::PeerRdmaTransfer);
    assert_eq!(trace_clone.fabric, FabricPath::Roce100GbNixl);
    assert!((trace_clone.flow_control_wait_ms - 1.5).abs() < 1e-9);
    assert!((trace_clone.predicted_ttft_ms - 100.0).abs() < 1e-9);
    assert_eq!(trace_clone.rollout_revision, 5);
    assert!(trace_clone.used_drift_fallback);
    assert!(!format!("{trace_clone:?}").is_empty());
}
