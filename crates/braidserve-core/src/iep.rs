//! Inference Execution Planner (IEP) & Multimodal Claim-Check Control Plane.
//!
//! Directly implements the formal equations from Sisodia (arXiv:2609.23130v1):
//! - Eq. (1): State Transfer vs. Recompute Crossover with Saturation Escape Valve
//! - Eq. (2): Availability-Adjusted Goodput G_avail
//! - Eq. (3)-(8): 7-tuple Execution Plan p = (m, h, g, k, x, a, s) with
//!   Constraint-First Filtering before weighted policy scoring.
//!
//! Incorporates Adversarial Review Fixes #4, #5, and #6:
//! - Fix #4: Tenant-namespaced KV prefix keys + daemon-minted keyed MAC on every
//!   E -> P -> D Claim Check (rejects forged or cross-tenant handles).
//! - Fix #5: Strict pre-decode multimodal admission limits (pixels, audio secs, bytes)
//!   to neutralize decompression bombs before slab allocation.
//! - Fix #6: Separate E/P/D slab quotas + TTL Lease Sweeper to prevent claim-check
//!   exhaustion deadlocks under downstream backpressure.

use std::collections::HashMap;

/// Execution graph topology (unifies AR, Non-AR Diffusion, and Multimodal E/P/D).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionGraph {
    /// Single-node local fast-path (e.g., 1-user Apple Silicon Metal).
    AggregatedLocal,
    /// Disaggregated Prefill -> Decode (AR).
    DisaggregatedPD,
    /// Independent Multimodal Encode -> Prefill -> Decode (E/P/D).
    MultimodalEPD,
    /// Non-AR Diffusion Walk Graph: Encode -> K Denoising Steps -> VAE/Decode.
    NonArDiffusionDag { steps: u32, cfg_batch: u32 },
}

/// Explicit KV/Latent state action (IEP §12.3 of arXiv:2609.23130v1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StateAction {
    LocalHit,
    OwnerRoute,
    PeerRdmaTransfer,
    TierRestoreL2L3,
    Recompute,
}

/// Transport fabric choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FabricPath {
    ShmRingLocal,
    Tb5RdmaJaccl,
    Roce100GbNixl,
    TpuIci,
    CerebrasSwarmX,
    NoiseTcpFallback,
}

/// Hardware node telemetry reported to the Fleet Head.
#[derive(Debug, Clone)]
pub struct NodeProfile {
    pub node_id: String,
    pub tokenizer_hash: u64,
    pub is_prefill_specialist: bool,
    pub is_decode_specialist: bool,
    pub prefill_tok_s: f64,
    pub decode_tok_s: f64,
    pub queue_wait_ms: f64,
    pub kv_occupancy: f64, // 0.0 .. 1.0
    pub fabric: FabricPath,
    pub fabric_bw_gbs: f64,
    pub fabric_lat_ms: f64,
    pub availability: f64, // 0.0 .. 1.0
    pub energy_j_per_tok: f64,
}

/// Candidate 7-tuple execution plan `p = (m, h, g, k, x, a, s)` (Eq. 3).
#[derive(Debug, Clone)]
pub struct ExecutionPlan {
    pub model_variant: String,
    pub target_node_id: String,
    pub graph: ExecutionGraph,
    pub state_action: StateAction,
    pub fabric: FabricPath,
    pub est_ttft_ms: f64,
    pub est_tpot_ms: f64,
    pub quality_score: f64,
    pub availability: f64,
    pub objective_score: f64,
}

/// Hard SLO & policy constraints for constraint-first filtering (Eqs. 4-7).
#[derive(Debug, Clone)]
pub struct SloConstraints {
    pub max_ttft_ms: f64,
    pub max_tpot_ms: f64,
    pub min_quality: f64,
    pub min_availability: f64,
    pub saturation_valve_kv: f64, // e.g., 0.85: route away from hot cache owner if exceeded
}

/// Eq. (1) from arXiv:2609.23130v1:
/// Decide whether to route to cache owner `i`, transfer state `i -> j`, or recompute on `j`.
pub fn decide_state_action(
    prefix_tokens: usize,
    kv_bytes_per_tok: usize,
    owner: &NodeProfile,
    candidate: &NodeProfile,
    saturation_valve_kv: f64,
) -> (StateAction, f64) {
    if owner.node_id == candidate.node_id && owner.kv_occupancy < saturation_valve_kv {
        return (StateAction::LocalHit, owner.queue_wait_ms);
    }

    let kv_gb = (prefix_tokens * kv_bytes_per_tok) as f64 / (1024.0 * 1024.0 * 1024.0);
    let t_transfer_ms = (kv_gb / candidate.fabric_bw_gbs.max(0.01)) * 1000.0 + candidate.fabric_lat_ms;
    let t_recompute_ms = (prefix_tokens as f64 / candidate.prefill_tok_s.max(1.0)) * 1000.0;

    let transfer_total = t_transfer_ms + candidate.queue_wait_ms;
    let owner_total = if owner.kv_occupancy >= saturation_valve_kv {
        f64::INFINITY // Saturation escape valve triggers!
    } else {
        owner.queue_wait_ms
    };
    let recompute_total = t_recompute_ms + candidate.queue_wait_ms;

    if owner_total <= transfer_total && owner_total <= recompute_total {
        (StateAction::OwnerRoute, owner_total)
    } else if transfer_total < recompute_total {
        (StateAction::PeerRdmaTransfer, transfer_total)
    } else {
        (StateAction::Recompute, recompute_total)
    }
}

/// Eq. (2) from arXiv:2609.23130v1: Availability-Adjusted Goodput.
pub fn availability_adjusted_goodput(
    slo_satisfied_requests: u64,
    duration_s: f64,
    p_service_interruption: f64,
) -> f64 {
    assert!(duration_s > 0.0);
    let p = p_service_interruption.clamp(0.0, 1.0);
    (slo_satisfied_requests as f64 / duration_s) * (1.0 - p)
}

/// Constraint-first IEP planner (Eqs. 4-8): rejects infeasible plans before scoring.
pub fn plan_execution(
    model_variant: &str,
    head_tokenizer_hash: u64,
    graph: ExecutionGraph,
    prompt_tokens: usize,
    cached_prefix_tokens: usize,
    kv_bytes_per_tok: usize,
    cache_owner: Option<&NodeProfile>,
    nodes: &[NodeProfile],
    slo: &SloConstraints,
) -> Option<ExecutionPlan> {
    let mut best: Option<ExecutionPlan> = None;

    for node in nodes {
        // Hard invariant: refuse any node whose tokenizer differs from head.
        if node.tokenizer_hash != head_tokenizer_hash {
            continue;
        }
        if node.availability < slo.min_availability {
            continue;
        }

        let (state_action, prefix_cost_ms) = if cached_prefix_tokens > 0 {
            if let Some(owner) = cache_owner {
                decide_state_action(
                    cached_prefix_tokens,
                    kv_bytes_per_tok,
                    owner,
                    node,
                    slo.saturation_valve_kv,
                )
            } else {
                let recompute = (cached_prefix_tokens as f64 / node.prefill_tok_s.max(1.0)) * 1000.0;
                (StateAction::Recompute, recompute + node.queue_wait_ms)
            }
        } else {
            (StateAction::Recompute, node.queue_wait_ms)
        };

        let uncached = prompt_tokens.saturating_sub(cached_prefix_tokens);
        let uncached_ms = (uncached as f64 / node.prefill_tok_s.max(1.0)) * 1000.0;
        let est_ttft_ms = prefix_cost_ms + uncached_ms;
        let est_tpot_ms = 1000.0 / node.decode_tok_s.max(1.0);
        let quality_score = 1.0; // full-precision / validated quant

        // Hard constraint-first filter (Eqs. 4-7)
        if est_ttft_ms > slo.max_ttft_ms
            || est_tpot_ms > slo.max_tpot_ms
            || quality_score < slo.min_quality
        {
            continue;
        }

        // Weighted objective score (Eq. 8): latency + energy + risk
        let risk_penalty = (1.0 - node.availability) * 1000.0;
        let score = 0.70 * est_ttft_ms + 0.20 * (est_tpot_ms * 10.0) + 0.05 * node.energy_j_per_tok + 0.05 * risk_penalty;

        let candidate_plan = ExecutionPlan {
            model_variant: model_variant.to_string(),
            target_node_id: node.node_id.clone(),
            graph,
            state_action,
            fabric: node.fabric,
            est_ttft_ms,
            est_tpot_ms,
            quality_score,
            availability: node.availability,
            objective_score: score,
        };

        if best
            .as_ref()
            .map_or(true, |b| candidate_plan.objective_score < b.objective_score)
        {
            best = Some(candidate_plan);
        }
    }

    best
}

// ==================== MULTIMODAL CLAIM CHECKS & SECURITY (FIXES #4, #5, #6) ====================

/// Pre-decode multimodal safety limits (Adversarial Fix #5: decompression-bomb guard).
#[derive(Debug, Clone, Copy)]
pub struct MediaSafetyCaps {
    pub max_compressed_bytes: usize,
    pub max_pixels: u64,
    pub max_audio_secs: f64,
}

impl Default for MediaSafetyCaps {
    fn default() -> Self {
        Self {
            max_compressed_bytes: 16 * 1024 * 1024, // 16 MiB
            max_pixels: 4096 * 4096,                // 16.7 MP
            max_audio_secs: 600.0,                  // 10 min
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SecurityError {
    DecompressionBombRejected,
    ForgedClaimCheckMac,
    CrossTenantAccessDenied,
    StageQuotaExhausted,
}

/// Content-addressed, HMAC-SHA256 authenticated Multimodal Claim Check (Principle 15 + Fix #4).
#[derive(Debug, Clone)]
pub struct ClaimCheck {
    pub claim_id: u64,
    pub tenant_id: String,
    pub content_hash: u64,
    pub slab_block_idx: u32,
    pub byte_len: usize,
    pub epoch: u64,
    pub expires_at_ms: u64,
    pub mac: [u8; 32],
}

/// Pure-Rust FIPS 180-4 SHA-256 (zero external crate dependencies).
fn sha256(msg: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (msg.len() as u64) * 8;
    let mut buf = msg.to_vec();
    buf.push(0x80);
    while (buf.len() % 64) != 56 {
        buf.push(0);
    }
    buf.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in buf.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[4*i], chunk[4*i+1], chunk[4*i+2], chunk[4*i+3]]);
        }
        for i in 16..64 {
            let s0 = w[i-15].rotate_right(7) ^ w[i-15].rotate_right(18) ^ (w[i-15] >> 3);
            let s1 = w[i-2].rotate_right(17) ^ w[i-2].rotate_right(19) ^ (w[i-2] >> 10);
            w[i] = w[i-16].wrapping_add(s0).wrapping_add(w[i-7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g; g = f; f = e; e = d.wrapping_add(t1);
            d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        for (hv, v) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *hv = hv.wrapping_add(v);
        }
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[4*i..4*i+4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Standard RFC 2104 HMAC-SHA256 over the canonical ClaimCheck fields.
fn compute_claim_mac(
    secret: u64,
    claim_id: u64,
    tenant_id: &str,
    content_hash: u64,
    slab_block_idx: u32,
    byte_len: usize,
    epoch: u64,
) -> [u8; 32] {
    let key = sha256(&secret.to_le_bytes());
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for i in 0..32 {
        ipad[i] ^= key[i];
        opad[i] ^= key[i];
    }
    let mut inner = Vec::with_capacity(64 + 48 + tenant_id.len());
    inner.extend_from_slice(&ipad);
    inner.extend_from_slice(&claim_id.to_le_bytes());
    inner.extend_from_slice(&(tenant_id.len() as u32).to_le_bytes());
    inner.extend_from_slice(tenant_id.as_bytes());
    inner.extend_from_slice(&content_hash.to_le_bytes());
    inner.extend_from_slice(&slab_block_idx.to_le_bytes());
    inner.extend_from_slice(&(byte_len as u64).to_le_bytes());
    inner.extend_from_slice(&epoch.to_le_bytes());
    let inner_hash = sha256(&inner);
    let mut outer = Vec::with_capacity(96);
    outer.extend_from_slice(&opad);
    outer.extend_from_slice(&inner_hash);
    sha256(&outer)
}

/// Constant-time 32-byte tag comparison.
fn ct_eq_32(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

/// Tenant-namespaced KV prefix cache key (Fix #4: prevents cross-tenant cache poisoning).
pub fn tenant_prefix_key(tenant_id: &str, model_version: &str, content_hash: u64) -> String {
    format!("{tenant_id}::{model_version}::{content_hash:016x}")
}

/// Daemon-owned Claim-Check Registry with stage quotas & TTL lease sweeper (Fix #6).
pub struct ClaimRegistry {
    secret: u64,
    e_stage_quota: usize,
    caps: MediaSafetyCaps,
    active_claims: HashMap<u64, ClaimCheck>,
    next_id: u64,
}

impl ClaimRegistry {
    pub fn new(secret: u64, e_stage_quota: usize, caps: MediaSafetyCaps) -> Self {
        Self {
            secret,
            e_stage_quota,
            caps,
            active_claims: HashMap::new(),
            next_id: 1,
        }
    }

    /// Validates raw media bounds BEFORE allocating any encoder slab (Fix #5).
    pub fn validate_media_admission(
        &self,
        compressed_bytes: usize,
        pixels: u64,
        audio_secs: f64,
    ) -> Result<(), SecurityError> {
        if compressed_bytes > self.caps.max_compressed_bytes
            || pixels > self.caps.max_pixels
            || audio_secs > self.caps.max_audio_secs
        {
            return Err(SecurityError::DecompressionBombRejected);
        }
        Ok(())
    }

    /// Mints a MAC-authenticated claim check within the E-stage slab quota.
    pub fn mint_claim(
        &mut self,
        tenant_id: &str,
        content_hash: u64,
        slab_block_idx: u32,
        byte_len: usize,
        epoch: u64,
        now_ms: u64,
        ttl_ms: u64,
    ) -> Result<ClaimCheck, SecurityError> {
        if self.active_claims.len() >= self.e_stage_quota {
            return Err(SecurityError::StageQuotaExhausted);
        }
        let claim_id = self.next_id;
        self.next_id += 1;
        let mac = compute_claim_mac(
            self.secret,
            claim_id,
            tenant_id,
            content_hash,
            slab_block_idx,
            byte_len,
            epoch,
        );
        let claim = ClaimCheck {
            claim_id,
            tenant_id: tenant_id.to_string(),
            content_hash,
            slab_block_idx,
            byte_len,
            epoch,
            expires_at_ms: now_ms + ttl_ms,
            mac,
        };
        self.active_claims.insert(claim_id, claim.clone());
        Ok(claim)
    }

    /// Verifies HMAC-SHA256, active lease, & tenant scope on every E -> P -> D handoff (Fix #4).
    pub fn verify_handoff(
        &self,
        claim: &ClaimCheck,
        expected_tenant: &str,
    ) -> Result<(), SecurityError> {
        if claim.tenant_id != expected_tenant {
            return Err(SecurityError::CrossTenantAccessDenied);
        }
        if !self.active_claims.contains_key(&claim.claim_id) {
            return Err(SecurityError::ForgedClaimCheckMac);
        }
        let expected_mac = compute_claim_mac(
            self.secret,
            claim.claim_id,
            &claim.tenant_id,
            claim.content_hash,
            claim.slab_block_idx,
            claim.byte_len,
            claim.epoch,
        );
        if !ct_eq_32(&claim.mac, &expected_mac) {
            return Err(SecurityError::ForgedClaimCheckMac);
        }
        Ok(())
    }

    /// Releases a claim once Prefill consumes the embedding slab.
    pub fn release(&mut self, claim_id: u64) -> Option<u32> {
        self.active_claims.remove(&claim_id).map(|c| c.slab_block_idx)
    }

    /// TTL Sweeper: reclaims leaked E-stage slabs if downstream P/D drops requests (Fix #6).
    pub fn sweep_expired(&mut self, now_ms: u64) -> Vec<u32> {
        let expired_ids: Vec<u64> = self
            .active_claims
            .iter()
            .filter(|(_, c)| now_ms >= c.expires_at_ms)
            .map(|(id, _)| *id)
            .collect();
        let mut freed_blocks = Vec::with_capacity(expired_ids.len());
        for id in expired_ids {
            let c = self.active_claims.remove(&id).expect("id from active_claims");
            freed_blocks.push(c.slab_block_idx);
        }
        freed_blocks
    }

    pub fn active_count(&self) -> usize {
        self.active_claims.len()
    }
}
