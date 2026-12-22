use braidserve_core::scheduler::{
    QosClass, RequestItem, TickDecision, UnifiedTickScheduler, WorkloadKind,
};
use braidserve_core::wal::{SessionStatus, SessionWal};
use std::io::ErrorKind;

fn ar_req(
    id: u64,
    qos: QosClass,
    shared_prefix_tokens: usize,
    target_tokens: usize,
    kv_blocks_needed: usize,
) -> RequestItem {
    RequestItem {
        id,
        tenant_id: format!("tenant_{id}"),
        qos,
        kind: WorkloadKind::Autoregressive {
            prompt_tokens: 1024.max(shared_prefix_tokens),
            shared_prefix_tokens,
            generated_tokens: 0,
            target_tokens,
        },
        wait_ticks: 0,
        preempted_decode_replay: false,
        kv_blocks_needed,
    }
}

fn diff_req(
    id: u64,
    qos: QosClass,
    total_steps: u32,
    step_cost_ms: u32,
    kv_blocks_needed: usize,
) -> RequestItem {
    RequestItem {
        id,
        tenant_id: format!("tenant_{id}"),
        qos,
        kind: WorkloadKind::NonArDiffusion {
            current_step: 0,
            total_steps,
            step_cost_ms,
        },
        wait_ticks: 0,
        preempted_decode_replay: false,
        kv_blocks_needed,
    }
}

#[test]
fn test_qos_age_up_all_variants() {
    assert_eq!(QosClass::Background.age_up(), QosClass::Agent);
    assert_eq!(QosClass::Agent.age_up(), QosClass::Completion);
    assert_eq!(QosClass::Completion.age_up(), QosClass::Interactive);
    assert_eq!(QosClass::Interactive.age_up(), QosClass::Interactive);
}

#[test]
fn test_single_user_fast_path_twice_and_mark_prefix_cached() {
    let mut sched = UnifiedTickScheduler::new(4, 16);
    sched.mark_prefix_cached(1);

    sched.submit(ar_req(7, QosClass::Interactive, 0, 5, 2));

    // 1st tick: pops from waiting into running
    assert_eq!(
        sched.step_tick(),
        TickDecision::SingleUserFastPath {
            req_id: 7,
            spec_gamma: 5
        }
    );
    assert_eq!(sched.running_len(), 1);
    assert_eq!(sched.waiting_len(), 0);

    // 2nd tick: already in running, so waiting.pop() is None
    assert_eq!(
        sched.step_tick(),
        TickDecision::SingleUserFastPath {
            req_id: 7,
            spec_gamma: 5
        }
    );
    assert_eq!(sched.fast_path_hits(), 2);

    assert!(sched.disconnect_client(7));
    assert!(!sched.disconnect_client(7));
}

#[test]
fn test_priority_aging_in_step_tick_and_lone_background_budget() {
    // 1 lane: long-running Background request occupies the lane (budget == 2000ms),
    // while a waiting Background request stays blocked for >= 4 ticks and ages up.
    let mut sched = UnifiedTickScheduler::new(1, 16);
    sched.submit(ar_req(1, QosClass::Background, 0, 6, 2));

    // Tick 1: admits id=1, full lane, no interactive -> tick_budget_ms == 2000
    let d1 = sched.step_tick();
    assert_eq!(
        d1,
        TickDecision::ScheduledPlan {
            admitted_ids: vec![1],
            preempted_ids: vec![],
            held_for_prefix: vec![],
            diffusion_steps_run: vec![],
            tick_budget_ms: 2000,
            halving_retries: 0,
        }
    );

    // Submit waiting Background request id=2; it will be blocked for 4 ticks and age up to Agent.
    sched.submit(ar_req(2, QosClass::Background, 0, 1, 2));
    for _ in 0..4 {
        let _ = sched.step_tick();
    }
    // Wait until id=1 finishes and id=2 is admitted and completes.
    for _ in 0..4 {
        let _ = sched.step_tick();
    }
    assert_eq!(sched.running_len(), 0);
    assert_eq!(sched.waiting_len(), 0);
}

#[test]
fn test_preemption_loop_breaks_when_all_running_are_interactive() {
    let mut sched = UnifiedTickScheduler::new(2, 16);
    sched.submit(ar_req(1, QosClass::Interactive, 0, 3, 2));
    sched.submit(ar_req(2, QosClass::Interactive, 0, 3, 2));
    sched.submit(ar_req(3, QosClass::Interactive, 0, 3, 2));

    // Tick 1: admits 1 and 2, leaves 3 waiting
    let d1 = sched.step_tick();
    match d1 {
        TickDecision::ScheduledPlan {
            admitted_ids,
            preempted_ids,
            ..
        } => {
            assert_eq!(admitted_ids, vec![1, 2]);
            assert!(preempted_ids.is_empty());
        }
        other => panic!("unexpected {other:?}"),
    }

    // Tick 2: waiting has Interactive id=3, running has 2 Interactive lanes -> preemption loop breaks
    let d2 = sched.step_tick();
    match d2 {
        TickDecision::ScheduledPlan {
            admitted_ids,
            preempted_ids,
            ..
        } => {
            assert!(admitted_ids.is_empty());
            assert!(preempted_ids.is_empty());
        }
        other => panic!("unexpected {other:?}"),
    }
    assert_eq!(sched.running_len(), 2);
    assert_eq!(sched.waiting_len(), 1);
}

#[test]
fn test_shared_prefix_hold_then_admit_after_leader_retires() {
    let mut sched = UnifiedTickScheduler::new(2, 16);

    // Leader Agent with >=1024 shared prefix tokens, target_tokens = 2
    sched.submit(ar_req(10, QosClass::Agent, 2048, 2, 2));
    let d1 = sched.step_tick();
    match d1 {
        TickDecision::ScheduledPlan {
            admitted_ids,
            held_for_prefix,
            ..
        } => {
            assert_eq!(admitted_ids, vec![10]);
            assert!(held_for_prefix.is_empty());
        }
        other => panic!("unexpected {other:?}"),
    }
    assert_eq!(sched.running_len(), 1);

    // Follower Agent with >=1024 shared prefix tokens arrives while leader is running
    // and prefix is not yet cached. Free lane exists, so follower must be held.
    sched.submit(ar_req(11, QosClass::Agent, 2048, 1, 2));
    let d2 = sched.step_tick();
    match d2 {
        TickDecision::ScheduledPlan {
            admitted_ids,
            held_for_prefix,
            ..
        } => {
            assert!(admitted_ids.is_empty());
            assert_eq!(held_for_prefix, vec![11]);
        }
        other => panic!("unexpected {other:?}"),
    }
    // Leader finished on tick 2 (generated 2/2) and populated cached_prefixes(1).
    assert_eq!(sched.running_len(), 0);
    assert_eq!(sched.waiting_len(), 1);

    // Tick 3: prefix is cached and leader retired -> follower admits and finishes.
    let d3 = sched.step_tick();
    match d3 {
        TickDecision::ScheduledPlan {
            admitted_ids,
            held_for_prefix,
            ..
        } => {
            assert_eq!(admitted_ids, vec![11]);
            assert!(held_for_prefix.is_empty());
        }
        other => panic!("unexpected {other:?}"),
    }
    assert_eq!(sched.running_len(), 0);
    assert_eq!(sched.waiting_len(), 0);
}

#[test]
fn test_diffusion_step_skipped_when_cost_exceeds_remaining_slack() {
    let mut sched = UnifiedTickScheduler::new(2, 16);

    // Interactive AR reserves slack to 150ms; diffusion step costs 200ms -> skipped!
    sched.submit(ar_req(1, QosClass::Interactive, 0, 2, 2));
    sched.submit(diff_req(2, QosClass::Background, 1, 200, 2));

    let d1 = sched.step_tick();
    match d1 {
        TickDecision::ScheduledPlan {
            admitted_ids,
            diffusion_steps_run,
            tick_budget_ms,
            ..
        } => {
            assert_eq!(admitted_ids, vec![1, 2]);
            assert!(
                diffusion_steps_run.is_empty(),
                "200ms diffusion step must be skipped when interactive slack is 150ms"
            );
            assert_eq!(tick_budget_ms, 500);
        }
        other => panic!("unexpected {other:?}"),
    }

    // Tick 2: Interactive finishes (generated 2/2); diffusion still skipped on this tick
    // because interactive was present at arbitration time.
    let d2 = sched.step_tick();
    match d2 {
        TickDecision::ScheduledPlan {
            diffusion_steps_run,
            ..
        } => {
            assert!(diffusion_steps_run.is_empty());
        }
        other => panic!("unexpected {other:?}"),
    }
    assert_eq!(sched.running_len(), 1);

    // Tick 3: Only diffusion remains -> no interactive present, slack == 500ms >= 200ms -> runs and retires!
    let d3 = sched.step_tick();
    match d3 {
        TickDecision::ScheduledPlan {
            diffusion_steps_run,
            ..
        } => {
            assert_eq!(diffusion_steps_run, vec![2]);
        }
        other => panic!("unexpected {other:?}"),
    }
    assert_eq!(sched.running_len(), 0);
}

#[test]
fn test_wal_disk_replay_edge_cases() {
    let tmp = std::env::temp_dir().join("braidserve_cov_wal_replay_edges.log");
    let _ = std::fs::remove_file(&tmp);

    // Craft a WAL file with:
    // - blank line
    // - unknown tag
    // - INIT with empty prompt
    // - TOK for unknown session
    // - TOK with out-of-order seq
    // - valid TOK
    // - FAULT for unknown session
    // - DONE for unknown session
    // - valid FAULT (1x -> still Active) and valid DONE
    fn crc32(data: &[u8]) -> u32 {
        let mut crc: u32 = 0xFFFF_FFFF;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }
    let sign = |p: &str| format!("{p}|CRC={:08x}", crc32(p.as_bytes()));
    let raw = [
        String::new(),
        "TOK|50|2|99|CRC=deadbeef".to_string(), // corrupted CRC -> discarded
        "TOK|50|2|99".to_string(),              // torn line without CRC -> discarded
        sign("UNKNOWN_TAG|1|2|3"),
        sign("INIT|50|t|9|"),
        sign("TOK|999|1|77"),
        sign("TOK|50|5|88"),
        sign("TOK|50|1|42"),
        sign("FAULT|999"),
        sign("DONE|999"),
        sign("FAULT|50"),
        sign("DONE|50"),
    ]
    .join("\n")
        + "\n";
    std::fs::write(&tmp, raw).unwrap();

    let mut wal = SessionWal::open(&tmp, false).unwrap();
    // Delimiter injection rejected cleanly
    assert!(wal.create_session(51, "bad|tenant", 1, vec![1]).is_err());
    assert!(wal.get(999).is_none());
    let rec = wal.get(50).unwrap();
    assert!(rec.prompt_tokens.is_empty());
    assert_eq!(rec.committed_tokens, vec![42]);
    assert_eq!(rec.last_acked_seq, 1);
    assert_eq!(rec.fault_count, 1);
    assert_eq!(rec.status, SessionStatus::Completed);
    assert_eq!(rec.resume_prefix(), vec![42]);

    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn test_wal_unknown_session_error_paths() {
    let mut wal = SessionWal::in_memory();
    assert!(wal.path().is_none());
    assert_eq!(wal.fsync_calls(), 0);

    // commit_token on unknown session -> NotFound
    let err = wal.commit_token(404, 1).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::NotFound);

    // record_fault on unknown session -> NotFound
    let err = wal.record_fault(404).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::NotFound);

    // complete_session on unknown session -> Ok(()) (no-op)
    assert!(wal.complete_session(404).is_ok());

    // fork_session on unknown parent -> NotFound
    let err = wal.fork_session(404, 405).unwrap_err();
    assert_eq!(err.kind(), ErrorKind::NotFound);
}


#[test]
fn test_scheduler_zero_target_tokens_and_waiting_disconnect() {
    let mut sched = UnifiedTickScheduler::new(1, 16);
    sched.submit(RequestItem {
        id: 501,
        tenant_id: "t".into(),
        qos: QosClass::Agent,
        kind: WorkloadKind::Autoregressive {
            prompt_tokens: 64,
            shared_prefix_tokens: 0,
            generated_tokens: 0,
            target_tokens: 0,
        },
        wait_ticks: 0,
        preempted_decode_replay: false,
        kv_blocks_needed: 1,
    });
    sched.submit(RequestItem {
        id: 502,
        tenant_id: "t".into(),
        qos: QosClass::Background,
        kind: WorkloadKind::Autoregressive {
            prompt_tokens: 64,
            shared_prefix_tokens: 0,
            generated_tokens: 0,
            target_tokens: 1,
        },
        wait_ticks: 0,
        preempted_decode_replay: false,
        kv_blocks_needed: 1,
    });
    assert!(sched.disconnect_client(502));
    let _ = sched.step_tick();
    assert_eq!(sched.running_len(), 0);
}
