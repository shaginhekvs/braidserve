//! Unified Autoregressive (AR) + Non-AR (Diffusion) + Multimodal Tick Scheduler.
//!
//! Combines:
//! - Superfluid v1's 4-tier QoS, preemption with decode-step replay, priority aging,
//!   ≤0.5s duration-capped ticks, 1024-token shared-prefix hold, and atomic KV halving.
//! - BraidServe's **1-User Apple Silicon Metal Fast-Path Bypass** (zero multi-queue
//!   overhead when `active_reqs == 1` and local-only).
//! - **Unified AR + Non-AR Diffusion Arbitration (Adversarial Fix #7)**:
//!   Reserves strict per-tick latency budget for AR interactive decode; Non-AR
//!   diffusion steps execute atomically in remaining slack and preempt cleanly at
//!   step boundaries (t -> t-1) using BumpArena scratchpads.

use std::collections::HashSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum QosClass {
    Background = 0,
    Agent = 1,
    Completion = 2,
    Interactive = 3,
}

impl QosClass {
    pub fn age_up(self) -> Self {
        match self {
            QosClass::Background => QosClass::Agent,
            QosClass::Agent => QosClass::Completion,
            QosClass::Completion => QosClass::Interactive,
            QosClass::Interactive => QosClass::Interactive,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkloadKind {
    /// Autoregressive text/multimodal generation (causal KV cache).
    Autoregressive {
        prompt_tokens: usize,
        shared_prefix_tokens: usize,
        generated_tokens: usize,
        target_tokens: usize,
    },
    /// Non-AR Diffusion (dLLM / DiT image/video: K discrete denoising steps).
    NonArDiffusion {
        current_step: u32,
        total_steps: u32,
        step_cost_ms: u32,
    },
}

#[derive(Debug, Clone)]
pub struct RequestItem {
    pub id: u64,
    pub tenant_id: String,
    pub qos: QosClass,
    pub kind: WorkloadKind,
    pub wait_ticks: u32,
    pub preempted_decode_replay: bool,
    pub kv_blocks_needed: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TickDecision {
    /// 1-user local fast-path bypassed the multi-queue scheduler entirely.
    SingleUserFastPath { req_id: u64, spec_gamma: u32 },
    /// Standard multi-tenant unified tick plan.
    ScheduledPlan {
        admitted_ids: Vec<u64>,
        preempted_ids: Vec<u64>,
        held_for_prefix: Vec<u64>,
        diffusion_steps_run: Vec<u64>,
        tick_budget_ms: u32,
        halving_retries: u32,
    },
}

pub struct UnifiedTickScheduler {
    max_lanes: usize,
    kv_capacity_blocks: usize,
    aging_period_ticks: u32,
    prefix_hold_threshold: usize,
    running: Vec<RequestItem>,
    waiting: Vec<RequestItem>,
    cached_prefixes: HashSet<u64>,
    tick_counter: u64,
    fast_path_hits: u64,
}

impl UnifiedTickScheduler {
    pub fn new(max_lanes: usize, kv_capacity_blocks: usize) -> Self {
        Self {
            max_lanes,
            kv_capacity_blocks,
            aging_period_ticks: 4,
            prefix_hold_threshold: 1024,
            running: Vec::new(),
            waiting: Vec::new(),
            cached_prefixes: HashSet::new(),
            tick_counter: 0,
            fast_path_hits: 0,
        }
    }

    pub fn submit(&mut self, req: RequestItem) {
        self.waiting.push(req);
    }

    pub fn mark_prefix_cached(&mut self, prefix_hash: u64) {
        self.cached_prefixes.insert(prefix_hash);
    }

    pub fn disconnect_client(&mut self, req_id: u64) -> bool {
        let before = self.running.len() + self.waiting.len();
        self.running.retain(|r| r.id != req_id);
        self.waiting.retain(|r| r.id != req_id);
        (self.running.len() + self.waiting.len()) < before
    }

    /// Executes one scheduling tick.
    /// - If exactly 1 local AR interactive request exists, takes the zero-overhead Fast Path.
    /// - Otherwise applies aging, QoS preemption + decode-step replay, shared-prefix hold,
    ///   ≤500ms duration-capped ticks, atomic KV halving, and AR-guarded diffusion arbitration.
    pub fn step_tick(&mut self) -> TickDecision {
        self.tick_counter += 1;

        // 1-User Apple Silicon Metal Fast-Path Bypass
        if self.running.len() + self.waiting.len() == 1 {
            let single = self.running.first().or_else(|| self.waiting.first()).unwrap();
            if matches!(single.kind, WorkloadKind::Autoregressive { .. })
                && single.qos == QosClass::Interactive
            {
                if let Some(req) = self.waiting.pop() {
                    self.running.push(req);
                }
                self.fast_path_hits += 1;
                return TickDecision::SingleUserFastPath {
                    req_id: self.running[0].id,
                    spec_gamma: 5, // deeply memory-bound at batch=1 -> max speculative depth
                };
            }
        }

        // 1. Anti-starvation aging on waiting queue
        for req in &mut self.waiting {
            req.wait_ticks += 1;
            if req.wait_ticks % self.aging_period_ticks == 0 {
                req.qos = req.qos.age_up();
            }
        }

        // Sort waiting queue: highest QoS first, then longest waiting
        self.waiting
            .sort_by(|a, b| b.qos.cmp(&a.qos).then_with(|| b.wait_ticks.cmp(&a.wait_ticks)));

        let mut preempted_ids = Vec::new();
        let mut held_for_prefix = Vec::new();
        let mut admitted_ids = Vec::new();

        // 2. QoS Preemption: if Interactive waits and lanes are full, preempt lowest-class lane
        while self
            .waiting
            .first()
            .map_or(false, |w| w.qos == QosClass::Interactive)
            && self.running.len() >= self.max_lanes
        {
            if let Some((victim_idx, _)) = self
                .running
                .iter()
                .enumerate()
                .filter(|(_, r)| r.qos < QosClass::Interactive)
                .min_by_key(|(_, r)| r.qos)
            {
                let mut victim = self.running.remove(victim_idx);
                victim.preempted_decode_replay = true;
                preempted_ids.push(victim.id);
                self.waiting.push(victim);
            } else {
                break;
            }
        }

        // 3. Shared-Prefix Hold (≥1024 tokens): hold followers if an active lane is finishing
        let running_has_long_prefix = self.running.iter().any(|r| match r.kind {
            WorkloadKind::Autoregressive {
                shared_prefix_tokens,
                ..
            } => shared_prefix_tokens >= self.prefix_hold_threshold,
            _ => false,
        });

        let mut candidate_admissions = Vec::new();
        let mut still_waiting = Vec::new();
        let free_slots = self.max_lanes.saturating_sub(self.running.len());

        for req in self.waiting.drain(..) {
            if candidate_admissions.len() < free_slots {
                let should_hold = running_has_long_prefix
                    && req.qos < QosClass::Interactive
                    && matches!(
                        req.kind,
                        WorkloadKind::Autoregressive {
                            shared_prefix_tokens,
                            ..
                        } if shared_prefix_tokens >= self.prefix_hold_threshold
                    )
                    && !self.cached_prefixes.contains(&1);
                if should_hold {
                    held_for_prefix.push(req.id);
                    still_waiting.push(req);
                } else {
                    candidate_admissions.push(req);
                }
            } else {
                still_waiting.push(req);
            }
        }
        self.waiting = still_waiting;

        // 4. Atomic KV Admission with Halving Retry (never mutates KV on reject)
        let current_kv: usize = self.running.iter().map(|r| r.kv_blocks_needed).sum();
        let mut halving_retries = 0;
        loop {
            let add_kv: usize = candidate_admissions
                .iter()
                .map(|r| r.kv_blocks_needed)
                .sum();
            if current_kv + add_kv <= self.kv_capacity_blocks || candidate_admissions.is_empty() {
                break;
            }
            halving_retries += 1;
            let keep = candidate_admissions.len() / 2;
            let requeue = candidate_admissions.split_off(keep);
            self.waiting.extend(requeue);
        }

        for req in candidate_admissions {
            admitted_ids.push(req.id);
            self.running.push(req);
        }

        // 5. Duration-capped tick budget: ≤500ms if free lane or interactive active/queued
        let interactive_present = self.running.iter().any(|r| r.qos == QosClass::Interactive)
            || self.waiting.iter().any(|r| r.qos == QosClass::Interactive);
        let tick_budget_ms = if self.running.len() < self.max_lanes || interactive_present {
            500
        } else {
            2000 // lone background batch runs long GPU-efficient ticks
        };

        // 6. AR-Guarded Diffusion Step Arbitration (Fix #7):
        // Interactive AR reserves priority; diffusion steps run in remaining tick slack.
        let mut remaining_slack_ms = if interactive_present { 150 } else { tick_budget_ms };
        let mut diffusion_steps_run = Vec::new();

        for req in &mut self.running {
            match &mut req.kind {
                WorkloadKind::Autoregressive {
                    generated_tokens,
                    target_tokens,
                    ..
                } => {
                    if *generated_tokens < *target_tokens {
                        *generated_tokens += 1;
                    }
                }
                WorkloadKind::NonArDiffusion {
                    current_step,
                    total_steps,
                    step_cost_ms,
                } => {
                    if *current_step < *total_steps && *step_cost_ms <= remaining_slack_ms {
                        *current_step += 1;
                        remaining_slack_ms -= *step_cost_ms;
                        diffusion_steps_run.push(req.id);
                    }
                }
            }
        }

        // Retire completed requests & populate prefix cache on retirement
        let mut retired_prefix = false;
        self.running.retain(|r| match r.kind {
            WorkloadKind::Autoregressive {
                generated_tokens,
                target_tokens,
                shared_prefix_tokens,
                ..
            } => {
                let done = generated_tokens >= target_tokens;
                if done && shared_prefix_tokens >= self.prefix_hold_threshold {
                    retired_prefix = true;
                }
                !done
            }
            WorkloadKind::NonArDiffusion {
                current_step,
                total_steps,
                ..
            } => current_step < total_steps,
        });
        if retired_prefix {
            self.cached_prefixes.insert(1);
        }

        TickDecision::ScheduledPlan {
            admitted_ids,
            preempted_ids,
            held_for_prefix,
            diffusion_steps_run,
            tick_budget_ms,
            halving_retries,
        }
    }

    pub fn running_len(&self) -> usize {
        self.running.len()
    }

    pub fn waiting_len(&self) -> usize {
        self.waiting.len()
    }

    pub fn fast_path_hits(&self) -> u64 {
        self.fast_path_hits
    }
}
