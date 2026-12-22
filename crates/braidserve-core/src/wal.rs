//! ARIES Write-Ahead Log (WAL) with fsync-before-delivery, poison-pill quarantine,
//! and deterministic Counter-Based PRNG indexed by stream position.
//!
//! Incorporates Adversarial Review Fixes #2 and #3:
//! - Fix #2: Persists per-session `fault_count`; quarantines poison-pill requests
//!   after `MAX_FAULTS = 2` crashes instead of infinite replay crash loops.
//! - Fix #3: Stores committed token IDs + monotonic `last_acked_seq` so recovery
//!   resumes strictly from `orig_prompt + committed[0..last_acked_seq]`, never
//!   relying on re-sampling to reproduce already-delivered prefixes.

use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

/// Maximum crash-recovery retries before a request is quarantined as a poison pill.
pub const MAX_FAULTS: u32 = 2;

/// Deterministic counter-based PRNG (SplitMix64) indexed purely by `(seed, stream_pos)`.
/// Guarantees bit-exact identical random draws across preemption, resume, and fork.
#[inline]
pub fn counter_rng_u64(seed: u64, stream_pos: u64) -> u64 {
    let mut z = seed
        .wrapping_add(stream_pos.wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministic token sampler over `vocab_size` driven by `(seed, stream_pos)`.
#[inline]
pub fn sample_token_deterministic(seed: u64, stream_pos: u64, vocab_size: u32) -> u32 {
    assert!(vocab_size > 0);
    (counter_rng_u64(seed, stream_pos) % (vocab_size as u64)) as u32
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionStatus {
    Active,
    Completed,
    QuarantinedPoisonPill,
}

#[derive(Debug, Clone)]
pub struct SessionRecord {
    pub session_id: u64,
    pub tenant_id: String,
    pub seed: u64,
    pub prompt_tokens: Vec<u32>,
    pub committed_tokens: Vec<u32>,
    pub last_acked_seq: u64,
    pub fault_count: u32,
    pub status: SessionStatus,
}

impl SessionRecord {
    /// Returns the exact resume prefix (`prompt_tokens || committed_tokens[..last_acked_seq]`)
    /// so failover/crash recovery NEVER re-emits a delivered token (0 duplicates).
    pub fn resume_prefix(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.prompt_tokens.len() + self.committed_tokens.len());
        out.extend_from_slice(&self.prompt_tokens);
        let take = (self.last_acked_seq as usize).min(self.committed_tokens.len());
        out.extend_from_slice(&self.committed_tokens[..take]);
        out
    }
}

/// Durable append-only WAL enforcing fsync-before-delivery.
pub struct SessionWal {
    path: Option<PathBuf>,
    file: Option<File>,
    sync_on_write: bool,
    fsync_calls: u64,
    sessions: HashMap<u64, SessionRecord>,
}

/// Standard IEEE 802.3 CRC32 for WAL record torn-write detection.
fn wal_crc32(data: &[u8]) -> u32 {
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

impl SessionWal {
    /// Opens (or creates) a disk-backed WAL and replays existing records.
    pub fn open<P: AsRef<Path>>(path: P, sync_on_write: bool) -> io::Result<Self> {
        let p = path.as_ref().to_path_buf();
        let mut wal = Self {
            path: Some(p.clone()),
            file: None,
            sync_on_write,
            fsync_calls: 0,
            sessions: HashMap::new(),
        };
        if p.exists() {
            wal.replay_from_disk(&p)?;
        }
        let f = OpenOptions::new().create(true).append(true).open(&p)?;
        wal.file = Some(f);
        Ok(wal)
    }

    /// Creates an in-memory WAL for ultra-fast unit/fuzz testing.
    pub fn in_memory() -> Self {
        Self {
            path: None,
            file: None,
            sync_on_write: false,
            fsync_calls: 0,
            sessions: HashMap::new(),
        }
    }

    fn append_line(&mut self, payload: &str) -> io::Result<()> {
        if let Some(ref mut f) = self.file {
            let crc = wal_crc32(payload.as_bytes());
            writeln!(f, "{payload}|CRC={crc:08x}")?;
            f.flush()?;
            if self.sync_on_write {
                f.sync_data()?;
                self.fsync_calls += 1;
            }
        }
        Ok(())
    }

    fn replay_from_disk(&mut self, p: &Path) -> io::Result<()> {
        let f = File::open(p)?;
        let reader = BufReader::new(f);
        for line_res in reader.lines() {
            let line = line_res?;
            if line.trim().is_empty() {
                continue;
            }
            // Verify trailing CRC32 to discard torn or corrupted tail records cleanly.
            let Some((payload, crc_tag)) = line.rsplit_once("|CRC=") else {
                continue;
            };
            let Ok(recorded_crc) = u32::from_str_radix(crc_tag, 16) else {
                continue;
            };
            if wal_crc32(payload.as_bytes()) != recorded_crc {
                continue;
            }
            let parts: Vec<&str> = payload.split('|').collect();
            match parts[0] {
                "INIT" if parts.len() == 5 => {
                    let (Ok(sid), Ok(seed)) = (parts[1].parse::<u64>(), parts[3].parse::<u64>())
                    else {
                        continue;
                    };
                    let tenant = parts[2].to_string();
                    let prompt: Vec<u32> = if parts[4].is_empty() {
                        Vec::new()
                    } else {
                        parts[4].split(',').filter_map(|s| s.parse().ok()).collect()
                    };
                    self.sessions.insert(
                        sid,
                        SessionRecord {
                            session_id: sid,
                            tenant_id: tenant,
                            seed,
                            prompt_tokens: prompt,
                            committed_tokens: Vec::new(),
                            last_acked_seq: 0,
                            fault_count: 0,
                            status: SessionStatus::Active,
                        },
                    );
                }
                "TOK" if parts.len() == 4 => {
                    let (Ok(sid), Ok(seq), Ok(tok)) = (
                        parts[1].parse::<u64>(),
                        parts[2].parse::<u64>(),
                        parts[3].parse::<u32>(),
                    ) else {
                        continue;
                    };
                    if let Some(rec) = self.sessions.get_mut(&sid) {
                        if seq == rec.committed_tokens.len() as u64 + 1 {
                            rec.committed_tokens.push(tok);
                            rec.last_acked_seq = seq;
                        }
                    }
                }
                "FAULT" if parts.len() == 2 => {
                    let Ok(sid) = parts[1].parse::<u64>() else {
                        continue;
                    };
                    if let Some(rec) = self.sessions.get_mut(&sid) {
                        rec.fault_count += 1;
                        if rec.fault_count >= MAX_FAULTS {
                            rec.status = SessionStatus::QuarantinedPoisonPill;
                        }
                    }
                }
                "DONE" if parts.len() == 2 => {
                    let Ok(sid) = parts[1].parse::<u64>() else {
                        continue;
                    };
                    if let Some(rec) = self.sessions.get_mut(&sid) {
                        rec.status = SessionStatus::Completed;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    pub fn create_session(
        &mut self,
        session_id: u64,
        tenant_id: &str,
        seed: u64,
        prompt_tokens: Vec<u32>,
    ) -> io::Result<()> {
        if tenant_id.contains('|') || tenant_id.contains('\n') || tenant_id.contains('\r') {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "tenant_id contains forbidden WAL delimiter",
            ));
        }
        let prompt_str: Vec<String> = prompt_tokens.iter().map(|t| t.to_string()).collect();
        self.append_line(&format!(
            "INIT|{session_id}|{tenant_id}|{seed}|{}",
            prompt_str.join(",")
        ))?;
        self.sessions.insert(
            session_id,
            SessionRecord {
                session_id,
                tenant_id: tenant_id.to_string(),
                seed,
                prompt_tokens,
                committed_tokens: Vec::new(),
                last_acked_seq: 0,
                fault_count: 0,
                status: SessionStatus::Active,
            },
        );
        Ok(())
    }

    /// Commits a generated token to WAL and fsyncs BEFORE returning `Ok(seq)` for client delivery.
    pub fn commit_token(&mut self, session_id: u64, token_id: u32) -> io::Result<u64> {
        let seq = {
            let rec = self
                .sessions
                .get(&session_id)
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "unknown session"))?;
            if rec.status != SessionStatus::Active {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "session not active",
                ));
            }
            rec.committed_tokens.len() as u64 + 1
        };
        // WAL write + fsync happens BEFORE in-memory delivery acknowledgement.
        self.append_line(&format!("TOK|{session_id}|{seq}|{token_id}"))?;
        let rec = self.sessions.get_mut(&session_id).unwrap();
        rec.committed_tokens.push(token_id);
        rec.last_acked_seq = seq;
        Ok(seq)
    }

    /// Records a worker/megakernel fault for `session_id`. Quarantines after `MAX_FAULTS`.
    pub fn record_fault(&mut self, session_id: u64) -> io::Result<SessionStatus> {
        if !self.sessions.contains_key(&session_id) {
            return Err(io::Error::new(io::ErrorKind::NotFound, "unknown session"));
        }
        self.append_line(&format!("FAULT|{session_id}"))?;
        let rec = self.sessions.get_mut(&session_id).unwrap();
        rec.fault_count += 1;
        if rec.fault_count >= MAX_FAULTS {
            rec.status = SessionStatus::QuarantinedPoisonPill;
        }
        Ok(rec.status.clone())
    }

    pub fn complete_session(&mut self, session_id: u64) -> io::Result<()> {
        self.append_line(&format!("DONE|{session_id}"))?;
        if let Some(rec) = self.sessions.get_mut(&session_id) {
            rec.status = SessionStatus::Completed;
        }
        Ok(())
    }

    /// Forks a session at its current committed prefix without duplicating WAL history.
    pub fn fork_session(&mut self, parent_id: u64, child_id: u64) -> io::Result<()> {
        let (tenant, seed, prefix) = {
            let p = self
                .sessions
                .get(&parent_id)
                .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "parent not found"))?;
            (p.tenant_id.clone(), p.seed, p.resume_prefix())
        };
        self.create_session(child_id, &tenant, seed, prefix)
    }

    pub fn get(&self, session_id: u64) -> Option<&SessionRecord> {
        self.sessions.get(&session_id)
    }

    pub fn fsync_calls(&self) -> u64 {
        self.fsync_calls
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }
}
