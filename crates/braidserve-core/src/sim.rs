//! BLIS-style Fast In-Process Discrete-Event Policy Simulator (arXiv:2609.23130v1 §12.4)
//! plus Online Latency Calibrator with Drift Fallback (§13.3), Centralized Bounded Flow
//! Control (§6.2), Revision-Aware Graceful Drain (§9), and Decision-Level Causal Tracing (§6.4).

use crate::iep::{ExecutionGraph, FabricPath, StateAction};

/// Zero-alloc (`Copy`) decision-level causal trace span emitted per request (arXiv:2609.23130v1 §6.4).
#[derive(Debug, Clone, Copy)]
pub struct DecisionTrace {
    pub request_id: u64,
    pub chosen_node_id: u32,
    pub chosen_graph: ExecutionGraph,
    pub state_action: StateAction,
    pub fabric: FabricPath,
    pub flow_control_wait_ms: f64,
    pub predicted_ttft_ms: f64,
    pub rollout_revision: u32,
    pub used_drift_fallback: bool,
}

/// Online EWMA latency calibrator with automatic drift detection & roofline fallback (§13.3).
/// Replaces heavy external ML predictors (Reduction Principle).
#[derive(Debug, Clone)]
pub struct OnlineLatencyCalibrator {
    alpha: f64,
    scale_factor: f64,      // learned multiplier over physical roofline estimate
    ewma_rel_error: f64,    // rolling relative prediction error
    drift_threshold: f64,   // e.g., 0.25 -> fall back to pure roofline if error > 25%
    observations: u64,
}

impl OnlineLatencyCalibrator {
    pub fn new(alpha: f64, drift_threshold: f64) -> Self {
        Self {
            alpha,
            scale_factor: 1.0,
            ewma_rel_error: 0.0,
            drift_threshold,
            observations: 0,
        }
    }

    /// Predicts latency from `roofline_ms`. Returns `(predicted_ms, used_drift_fallback)`.
    pub fn predict(&self, roofline_ms: f64) -> (f64, bool) {
        if self.observations < 3 || self.ewma_rel_error > self.drift_threshold {
            // Safe fallback to deterministic physical roofline during cold-start or drift!
            (roofline_ms, self.observations >= 3)
        } else {
            (roofline_ms * self.scale_factor, false)
        }
    }

    /// Updates online calibration from observed wall-clock latency.
    pub fn observe(&mut self, roofline_ms: f64, actual_ms: f64) {
        if roofline_ms <= 0.0 {
            return;
        }
        let (pred, _) = self.predict(roofline_ms);
        let rel_err = ((actual_ms - pred).abs()) / actual_ms.max(1e-6);
        let ratio = (actual_ms / roofline_ms).clamp(0.25, 4.0);
        if self.observations == 0 {
            self.scale_factor = ratio;
            self.ewma_rel_error = rel_err;
        } else {
            self.scale_factor = (1.0 - self.alpha) * self.scale_factor + self.alpha * ratio;
            self.ewma_rel_error = (1.0 - self.alpha) * self.ewma_rel_error + self.alpha * rel_err;
        }
        self.observations += 1;
    }

    pub fn is_drifted(&self) -> bool {
        self.observations >= 3 && self.ewma_rel_error > self.drift_threshold
    }
}

/// Centralized bounded flow-control gate outside saturated backends (§6.2 & §15 Rule 6)
/// with revision-aware rolling-update drain support (§9).
#[derive(Debug, Clone)]
pub struct BoundedFlowGate {
    max_in_flight: usize,
    in_flight: usize,
    active_revision: u32,
    draining_nodes: Vec<String>,
    rejected_overload: u64,
}

impl BoundedFlowGate {
    pub fn new(max_in_flight: usize, active_revision: u32) -> Self {
        Self {
            max_in_flight,
            in_flight: 0,
            active_revision,
            draining_nodes: Vec::new(),
            rejected_overload: 0,
        }
    }

    /// Admits a request only if below bounded capacity AND target node is not draining.
    pub fn try_admit(&mut self, node_id: &str, node_revision: u32) -> Result<(), &'static str> {
        if self.draining_nodes.iter().any(|n| n == node_id) {
            return Err("NodeDraining");
        }
        if node_revision != self.active_revision {
            return Err("RevisionMismatch");
        }
        if self.in_flight >= self.max_in_flight {
            self.rejected_overload += 1;
            return Err("FlowControlSaturated");
        }
        self.in_flight += 1;
        Ok(())
    }

    pub fn release(&mut self) {
        self.in_flight = self.in_flight.saturating_sub(1);
    }

    pub fn mark_draining(&mut self, node_id: &str) {
        if !self.draining_nodes.iter().any(|n| n == node_id) {
            self.draining_nodes.push(node_id.to_string());
        }
    }

    pub fn rejected_overload(&self) -> u64 {
        self.rejected_overload
    }
}

/// §13.1 / §15 Rule 4 ("Do not disaggregate by ideology"):
/// Dynamically selects AggregatedLocal vs DisaggregatedPD vs MultimodalEPD from workload geometry.
pub fn select_topology_by_geometry(
    prompt_tokens: usize,
    has_multimodal_media: bool,
    fabric_bw_gbs: f64,
    kv_bytes_per_tok: usize,
    prefill_tok_s: f64,
) -> ExecutionGraph {
    if has_multimodal_media {
        return ExecutionGraph::MultimodalEPD;
    }
    // Check if KV transfer is at least 3x faster than recompute and prompt is long enough
    let kv_gb = (prompt_tokens * kv_bytes_per_tok) as f64 / (1024.0 * 1024.0 * 1024.0);
    let transfer_ms = (kv_gb / fabric_bw_gbs.max(0.01)) * 1000.0;
    let prefill_ms = (prompt_tokens as f64 / prefill_tok_s.max(1.0)) * 1000.0;

    if prompt_tokens >= 1024 && transfer_ms * 3.0 < prefill_ms {
        ExecutionGraph::DisaggregatedPD
    } else {
        ExecutionGraph::AggregatedLocal
    }
}

/// BLIS-style fast in-process policy simulator (§12.4): evaluates candidate SLO goodput
/// before committing scarce accelerator capacity.
#[derive(Debug, Clone)]
pub struct SimOutcome {
    pub total_requests: usize,
    pub slo_satisfied: usize,
    pub slo_goodput_rps: f64,
    pub p90_ttft_ms: f64,
}

pub fn simulate_policy(
    prompt_lengths: &[usize],
    prefill_tok_s: f64,
    fabric_bw_gbs: f64,
    kv_bytes_per_tok: usize,
    slo_ttft_ms: f64,
    use_disagg_and_prefix_cache: bool,
) -> SimOutcome {
    let mut ttfts = Vec::with_capacity(prompt_lengths.len());
    let mut satisfied = 0usize;
    let mut total_time_s = 0.0f64;

    for (i, &plen) in prompt_lengths.iter().enumerate() {
        let effective_uncached = if use_disagg_and_prefix_cache && i > 0 {
            (plen as f64 * 0.15) as usize // 85% shared agent prefix reuse
        } else {
            plen
        };
        let prefill_ms = (effective_uncached as f64 / prefill_tok_s.max(1.0)) * 1000.0;
        let kv_ms = if use_disagg_and_prefix_cache {
            let kv_gb = (plen * kv_bytes_per_tok) as f64 / (1024.0 * 1024.0 * 1024.0);
            ((kv_gb / fabric_bw_gbs.max(0.01)) * 1000.0) / 40.0 // layer-pipelined
        } else {
            0.0
        };
        let ttft = prefill_ms + kv_ms;
        ttfts.push(ttft);
        if ttft <= slo_ttft_ms {
            satisfied += 1;
        }
        total_time_s += ttft / 1000.0;
    }

    ttfts.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p90_idx = ((ttfts.len() as f64 * 0.90) as usize).min(ttfts.len().saturating_sub(1));
    let p90_ttft_ms = ttfts.get(p90_idx).copied().unwrap_or(0.0);
    let slo_goodput_rps = if total_time_s > 0.0 {
        satisfied as f64 / total_time_s
    } else {
        0.0
    };

    SimOutcome {
        total_requests: prompt_lengths.len(),
        slo_satisfied: satisfied,
        slo_goodput_rps,
        p90_ttft_ms,
    }
}
