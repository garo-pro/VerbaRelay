//! Peer index and job dispatching.
//!
//! The scheduler keeps every connected peer with its score and state. Incoming
//! jobs are split into work items (one per part) and queued. The dispatcher hands
//! each item to the free peer with the highest transcription score:
//!
//! 1. it sends an offer and waits for the peer to accept ("are you there?"),
//! 2. encrypts the audio for exactly this peer and streams it (a short recording goes
//!    out right behind the offer, which saves a round trip to the peer),
//! 3. forwards live segments and collects the final result,
//! 4. retries on another peer if the peer declines, times out or disconnects.
//!
//! A peer works on at most one item at a time.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio::sync::{Notify, mpsc, oneshot};
use tokio_util::sync::CancellationToken;
use tracing::{debug, info, warn};
use uuid::Uuid;
use verbarelay_protocol::crypto::{self, SessionKeys};
use verbarelay_protocol::frames::{AUDIO_CHUNK_SIZE, AudioChunk, pcm_to_bytes};
use verbarelay_protocol::messages::{
    BenchmarkRequest, BenchmarkResult, DECLINE_BUSY, DECLINE_MODEL_MISSING, DeviceInfo, ModelPolicy, ServerMessage,
};
use verbarelay_protocol::models::ModelSpec;
use verbarelay_protocol::transcript::{Segment, TranscriptResult};

use crate::config::ServerConfig;
use crate::db::{Db, PartRecord};

/// How long a peer that declined with "busy" is skipped.
const BUSY_COOLDOWN: Duration = Duration::from_secs(2);

/// Recordings up to this length are done so fast that a peer with a sleeping GPU loses
/// more time than a somewhat slower one with a warm GPU.
const SHORT_JOB_MS: u64 = 30_000;

/// How long a GPU keeps its clocks up after a job, without any help.
const WARM_AFTER_JOB: Duration = Duration::from_secs(1);

/// Something to send to a peer's WebSocket.
#[derive(Debug)]
// The channels hold few messages, so the size of the largest one does not matter.
#[allow(clippy::large_enum_variant)]
pub enum Outbound {
    Json(ServerMessage),
    Binary(Vec<u8>),
    Ping,
    Close,
}

/// A peer's answer to an offer.
#[derive(Debug, Clone)]
pub struct OfferAnswer {
    pub accept: bool,
    pub reason: Option<String>,
}

/// What a peer reports while working on an item.
#[derive(Debug)]
pub enum PartEvent {
    Segment(Segment),
    Finished(TranscriptResult),
    Failed { error: String, retryable: bool },
}

/// An item a peer is currently working on.
pub struct ActiveJob {
    keys: Arc<SessionKeys>,
    last_seq: Mutex<Option<u32>>,
    events: mpsc::UnboundedSender<PartEvent>,
}

/// One live connection of a peer.
pub struct PeerConn {
    pub id: Uuid,
    pub name: String,
    pub public_key: [u8; 32],
    pub tx: mpsc::Sender<Outbound>,
    pub closed: CancellationToken,
    /// Whether the peer understands [`ServerMessage::WarmUp`].
    pub can_warm_up: bool,
    /// The peer shows its score and wants to hear about changes.
    pub wants_score: bool,
    pending_offers: Mutex<HashMap<Uuid, oneshot::Sender<OfferAnswer>>>,
    active: Mutex<HashMap<Uuid, Arc<ActiveJob>>>,
}

/// Errors while handling a peer's result messages.
#[derive(Debug, thiserror::Error)]
pub enum ResultError {
    #[error("unknown job")]
    UnknownJob,
    #[error("invalid encoding")]
    Encoding,
    #[error("sequence number replayed")]
    Replay,
    #[error(transparent)]
    Crypto(#[from] crypto::CryptoError),
    #[error("invalid payload: {0}")]
    Payload(#[from] serde_json::Error),
}

impl PeerConn {
    pub fn new(id: Uuid, name: String, public_key: [u8; 32], tx: mpsc::Sender<Outbound>) -> Self {
        Self {
            id,
            name,
            public_key,
            tx,
            closed: CancellationToken::new(),
            can_warm_up: false,
            wants_score: false,
            pending_offers: Mutex::new(HashMap::new()),
            active: Mutex::new(HashMap::new()),
        }
    }

    /// Sends an offer, directly followed by `audio` if given, and waits for the answer.
    async fn offer(
        &self,
        offer: ServerMessage,
        audio: Vec<Outbound>,
        job_id: Uuid,
        timeout: Duration,
    ) -> Option<OfferAnswer> {
        let (tx, rx) = oneshot::channel();
        self.pending_offers.lock().unwrap().insert(job_id, tx);
        let answer = async {
            self.tx.send(Outbound::Json(offer)).await.ok()?;
            for message in audio {
                self.tx.send(message).await.ok()?;
            }
            tokio::select! {
                answer = rx => answer.ok(),
                () = self.closed.cancelled() => None,
                () = tokio::time::sleep(timeout) => None,
            }
        }
        .await;
        self.pending_offers.lock().unwrap().remove(&job_id);
        answer
    }

    /// Called by the WebSocket handler for an `offer_reply`.
    pub fn resolve_offer(&self, job_id: Uuid, answer: OfferAnswer) {
        if let Some(tx) = self.pending_offers.lock().unwrap().remove(&job_id) {
            let _ = tx.send(answer);
        }
    }

    fn register(&self, job_id: Uuid, job: Arc<ActiveJob>) {
        self.active.lock().unwrap().insert(job_id, job);
    }

    fn unregister(&self, job_id: Uuid) {
        self.active.lock().unwrap().remove(&job_id);
    }

    fn active_job(&self, job_id: Uuid) -> Result<Arc<ActiveJob>, ResultError> {
        self.active
            .lock()
            .unwrap()
            .get(&job_id)
            .cloned()
            .ok_or(ResultError::UnknownJob)
    }

    fn open(&self, job_id: Uuid, seq: u32, last: bool, sealed: &str) -> Result<(Arc<ActiveJob>, Vec<u8>), ResultError> {
        let job = self.active_job(job_id)?;
        {
            let mut last_seq = job.last_seq.lock().unwrap();
            if last_seq.is_some_and(|l| seq <= l) {
                return Err(ResultError::Replay);
            }
            *last_seq = Some(seq);
        }
        let bytes = verbarelay_protocol::messages::decode_sealed(sealed).ok_or(ResultError::Encoding)?;
        let plain = job.keys.open_result(seq, last, &bytes)?;
        Ok((job, plain))
    }

    /// Called by the WebSocket handler for a live segment.
    pub fn handle_segment(&self, job_id: Uuid, seq: u32, sealed: &str) -> Result<(), ResultError> {
        let (job, plain) = self.open(job_id, seq, false, sealed)?;
        let segment: Segment = serde_json::from_slice(&plain)?;
        let _ = job.events.send(PartEvent::Segment(segment));
        Ok(())
    }

    /// Called by the WebSocket handler for the final result.
    pub fn handle_finished(&self, job_id: Uuid, seq: u32, sealed: &str) -> Result<(), ResultError> {
        let (job, plain) = self.open(job_id, seq, true, sealed)?;
        let result: TranscriptResult = serde_json::from_slice(&plain)?;
        let _ = job.events.send(PartEvent::Finished(result));
        Ok(())
    }

    /// Called by the WebSocket handler when the peer reports a failure.
    pub fn handle_failed(&self, job_id: Uuid, error: String, retryable: bool) {
        if let Ok(job) = self.active_job(job_id) {
            let _ = job.events.send(PartEvent::Failed { error, retryable });
        }
    }
}

/// Live events of a job, consumed by the API handler (for streaming).
#[derive(Debug, Clone)]
pub enum JobEvent {
    Assigned { part: usize, peer: String },
    Segment { part: usize, segment: Segment },
}

/// Where one part of a job lies in the recording.
#[derive(Debug, Clone, Copy)]
pub struct PartRange {
    pub start_sample: usize,
    pub end_sample: usize,
}

impl PartRange {
    pub fn offset_ms(&self) -> u64 {
        self.start_sample as u64 * 1000 / u64::from(verbarelay_protocol::SAMPLE_RATE)
    }

    pub fn audio_ms(&self) -> u64 {
        (self.end_sample - self.start_sample) as u64 * 1000 / u64::from(verbarelay_protocol::SAMPLE_RATE)
    }
}

type Outcome = Result<Vec<TranscriptResult>, String>;

/// Restricts which peers may take a job (chosen by the API caller).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PeerFilter {
    /// Peer ids or names the job is meant for.
    pub only: Vec<String>,
    /// With `only`: fall back to any peer when none of them is connected or all declined.
    pub prefer: bool,
    /// Peer ids or names that must never get the job.
    pub exclude: Vec<String>,
}

impl PeerFilter {
    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.only.is_empty() && self.exclude.is_empty()
    }

    /// Whether the job must run on one of the listed peers (no fallback).
    fn requires(&self) -> bool {
        !self.only.is_empty() && !self.prefer
    }

    fn matches(entry: &str, id: Uuid, name: &str) -> bool {
        entry.eq_ignore_ascii_case(&id.to_string()) || entry == name || entry.eq_ignore_ascii_case(name)
    }

    fn excluded(&self, id: Uuid, name: &str) -> bool {
        self.exclude.iter().any(|e| Self::matches(e, id, name))
    }

    fn listed(&self, id: Uuid, name: &str) -> bool {
        self.only.iter().any(|e| Self::matches(e, id, name))
    }

    /// Whether a peer may be used at all (ignoring the `prefer` fallback).
    fn allows(&self, id: Uuid, name: &str) -> bool {
        !self.excluded(id, name) && (self.only.is_empty() || self.listed(id, name))
    }

    /// Whether a peer could end up with the job, counting the `prefer` fallback.
    fn may_use(&self, id: Uuid, name: &str) -> bool {
        if self.prefer {
            !self.excluded(id, name)
        } else {
            self.allows(id, name)
        }
    }
}

/// A transcription request.
pub struct Job {
    pub id: Uuid,
    pub model: Option<ModelSpec>,
    pub language: Option<String>,
    pub translate: bool,
    pub audio_ms: u64,
    pub parts: Vec<PartRange>,
    pub created: Instant,
    pub cancel: CancellationToken,
    pub peers: PeerFilter,
    pcm: Arc<Vec<i16>>,
    results: Mutex<Vec<Option<TranscriptResult>>>,
    events: mpsc::UnboundedSender<JobEvent>,
    outcome: Mutex<Option<oneshot::Sender<Outcome>>>,
    first_assigned: Mutex<Option<Instant>>,
    timings: Mutex<Timings>,
}

/// Where the time of a job went. For a split recording, the longest of its parts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Timings {
    /// Waiting for a free peer.
    pub queue: Duration,
    /// Between server and peer: from the offer to the result, without the peer's share.
    pub network: Duration,
    /// On the peer, around the engine. Older peers do not report it: it counts as network.
    pub peer: Duration,
    /// The transcription itself.
    pub engine: Duration,
}

impl Timings {
    fn of_part(queue: Duration, offered: Duration, result: &TranscriptResult) -> Self {
        let engine = Duration::from_millis(result.processing_ms);
        let peer = Duration::from_millis(result.peer_ms.unwrap_or(0)).saturating_sub(engine);
        Self {
            queue,
            network: offered.saturating_sub(engine + peer),
            peer,
            engine,
        }
    }

    fn include(&mut self, other: Self) {
        self.queue = self.queue.max(other.queue);
        self.network = self.network.max(other.network);
        self.peer = self.peer.max(other.peer);
        self.engine = self.engine.max(other.engine);
    }
}

/// Handles the caller keeps for a submitted job.
pub struct JobHandle {
    pub job: Arc<Job>,
    pub events: mpsc::UnboundedReceiver<JobEvent>,
    pub outcome: oneshot::Receiver<Outcome>,
}

impl Job {
    pub fn create(
        model: Option<ModelSpec>,
        language: Option<String>,
        translate: bool,
        pcm: Vec<i16>,
        split_points: &[usize],
        peers: PeerFilter,
    ) -> JobHandle {
        let mut bounds = vec![0];
        bounds.extend_from_slice(split_points);
        bounds.push(pcm.len());
        let parts: Vec<PartRange> = bounds
            .windows(2)
            .map(|w| PartRange {
                start_sample: w[0],
                end_sample: w[1],
            })
            .collect();
        let audio_ms = pcm.len() as u64 * 1000 / u64::from(verbarelay_protocol::SAMPLE_RATE);
        let (events_tx, events_rx) = mpsc::unbounded_channel();
        let (outcome_tx, outcome_rx) = oneshot::channel();
        let job = Arc::new(Self {
            id: Uuid::new_v4(),
            model,
            language,
            translate,
            audio_ms,
            results: Mutex::new(vec![None; parts.len()]),
            parts,
            created: Instant::now(),
            cancel: CancellationToken::new(),
            peers,
            pcm: Arc::new(pcm),
            events: events_tx,
            outcome: Mutex::new(Some(outcome_tx)),
            first_assigned: Mutex::new(None),
            timings: Mutex::new(Timings::default()),
        });
        JobHandle {
            job,
            events: events_rx,
            outcome: outcome_rx,
        }
    }

    pub fn is_done(&self) -> bool {
        self.cancel.is_cancelled() || self.outcome.lock().unwrap().is_none()
    }

    /// Time from submission until the first part was accepted by a peer.
    pub fn queue_time(&self) -> Option<Duration> {
        self.first_assigned
            .lock()
            .unwrap()
            .map(|t| t.duration_since(self.created))
    }

    pub fn timings(&self) -> Timings {
        *self.timings.lock().unwrap()
    }

    fn mark_assigned(&self, part: usize, peer: &str) {
        self.first_assigned.lock().unwrap().get_or_insert_with(Instant::now);
        let _ = self.events.send(JobEvent::Assigned {
            part,
            peer: peer.to_string(),
        });
    }

    /// Moves a part's segment onto the timeline of the whole recording.
    fn place(&self, part: usize, segment: &mut Segment) {
        let range = self.parts[part];
        let length = range.audio_ms();
        // Whisper's last timestamp may overshoot the audio slightly.
        segment.start_ms = segment.start_ms.min(length) + range.offset_ms();
        segment.end_ms = segment.end_ms.min(length) + range.offset_ms();
    }

    fn emit_segment(&self, part: usize, mut segment: Segment) {
        self.place(part, &mut segment);
        let _ = self.events.send(JobEvent::Segment { part, segment });
    }

    fn complete_part(&self, part: usize, mut result: TranscriptResult) {
        for s in &mut result.segments {
            self.place(part, s);
        }
        let mut results = self.results.lock().unwrap();
        results[part] = Some(result);
        if results.iter().all(Option::is_some) {
            let all = results.iter_mut().map(|r| r.take().expect("checked above")).collect();
            if let Some(tx) = self.outcome.lock().unwrap().take() {
                let _ = tx.send(Ok(all));
            }
        }
    }

    /// Fails the whole job and stops its other parts.
    pub fn fail(&self, error: String) {
        if let Some(tx) = self.outcome.lock().unwrap().take() {
            let _ = tx.send(Err(error));
        }
        self.cancel.cancel();
    }
}

/// One part of a job waiting for or running on a peer.
struct WorkItem {
    key: Uuid,
    job: Arc<Job>,
    part: usize,
    tried: Mutex<HashSet<Uuid>>,
    attempts: AtomicU32,
    enqueued_at: Instant,
    /// Why the last peer did not finish this part (shown when no peer is left).
    last_error: Mutex<Option<String>>,
}

impl WorkItem {
    fn is_short(&self) -> bool {
        self.job.parts[self.part].audio_ms() <= SHORT_JOB_MS
    }
}

struct PeerSlot {
    conn: Arc<PeerConn>,
    device: DeviceInfo,
    score: Option<f64>,
    score_model: Option<String>,
    models: HashSet<String>,
    downloading: HashSet<String>,
    busy: bool,
    /// The peer said it is busy (benchmark, model loading); ask again after this.
    busy_until: Option<Instant>,
    assigned: Option<Uuid>,
    /// Until then the GPU is assumed to be out of its power saving state.
    warm_until: Option<Instant>,
}

impl PeerSlot {
    fn rank(&self) -> f64 {
        self.score.unwrap_or(0.0)
    }

    fn is_free(&self) -> bool {
        self.assigned.is_none()
            && !self.busy
            && self.busy_until.is_none_or(|t| Instant::now() >= t)
            && !self.conn.closed.is_cancelled()
    }

    fn is_warm(&self) -> bool {
        self.warm_until.is_some_and(|t| Instant::now() < t)
    }

    /// The best peer for a job: the fastest, or for a short job a warm one that is at
    /// least half as fast.
    fn fastest<'a>(slots: impl Iterator<Item = &'a PeerSlot>, short: bool) -> Option<&'a PeerSlot> {
        let slots: Vec<&PeerSlot> = slots.collect();
        let top = slots.iter().map(|s| s.rank()).fold(0.0, f64::max);
        let ready = |s: &PeerSlot| short && s.is_warm() && s.rank() * 2.0 >= top;
        slots
            .into_iter()
            .max_by(|a, b| ready(a).cmp(&ready(b)).then(a.rank().total_cmp(&b.rank())))
    }

    fn has_model(&self, model: Option<&ModelSpec>) -> bool {
        match model {
            Some(m) => self.models.contains(&m.name),
            None => !self.models.is_empty(),
        }
    }
}

#[derive(Default)]
struct State {
    peers: HashMap<Uuid, PeerSlot>,
    queue: VecDeque<Arc<WorkItem>>,
}

/// A snapshot of a connected peer for status output.
#[derive(Debug, Clone, serde::Serialize)]
pub struct PeerStatus {
    pub id: Uuid,
    pub name: String,
    pub accelerator: String,
    pub backend: String,
    pub score: Option<f64>,
    pub working: bool,
    pub models: Vec<String>,
}

/// The peer index and dispatcher.
pub struct Scheduler {
    config: Arc<ServerConfig>,
    db: Arc<Db>,
    state: Mutex<State>,
    wake: Notify,
}

impl Scheduler {
    pub fn new(config: Arc<ServerConfig>, db: Arc<Db>) -> Arc<Self> {
        Arc::new(Self {
            config,
            db,
            state: Mutex::new(State::default()),
            wake: Notify::new(),
        })
    }

    /// The model policy sent to peers.
    pub fn policy(&self) -> ModelPolicy {
        ModelPolicy {
            enforced: self
                .config
                .models
                .enforce
                .then(|| self.config.model(&self.config.models.default))
                .flatten(),
            allowed: self.config.allowed_models(),
        }
    }

    fn enforced_model_name(&self) -> Option<String> {
        self.config.models.enforce.then(|| self.config.models.default.clone())
    }

    /// Registers a peer after its hello. Replaces an older connection of the same peer.
    /// Returns the benchmark request to send, if the peer has no valid score.
    pub fn add_peer(
        &self,
        conn: Arc<PeerConn>,
        device: DeviceInfo,
        models: Vec<String>,
        busy: bool,
        stored_score: Option<f64>,
        stored_score_model: Option<String>,
    ) -> Option<BenchmarkRequest> {
        let enforced = self.enforced_model_name();
        let score_valid = match (&enforced, &stored_score_model) {
            (Some(e), Some(m)) => e == m,
            (None, Some(_)) => true,
            _ => false,
        } && stored_score.is_some();

        let slot = PeerSlot {
            conn: conn.clone(),
            device,
            score: score_valid.then_some(stored_score).flatten(),
            score_model: score_valid.then_some(stored_score_model).flatten(),
            models: models.into_iter().collect(),
            downloading: HashSet::new(),
            busy,
            busy_until: None,
            assigned: None,
            warm_until: None,
        };
        let old = self.state.lock().unwrap().peers.insert(conn.id, slot);
        if let Some(old) = old {
            info!(peer = %conn.id, "replacing older connection of the same peer");
            old.conn.closed.cancel();
            let _ = old.conn.tx.try_send(Outbound::Close);
        }
        self.wake.notify_one();

        if score_valid {
            None
        } else {
            Some(BenchmarkRequest {
                model: enforced.and_then(|n| self.config.model(&n)),
            })
        }
    }

    /// Removes a peer when its connection ends (only if it is still the same connection).
    pub fn remove_peer(&self, conn: &Arc<PeerConn>) {
        let mut state = self.state.lock().unwrap();
        if state.peers.get(&conn.id).is_some_and(|s| Arc::ptr_eq(&s.conn, conn)) {
            state.peers.remove(&conn.id);
        }
        drop(state);
        self.wake.notify_one();
    }

    /// The peer reported a new set of models on disk.
    /// The benchmark request from the welcome stays pending on the peer until
    /// the model is there, so no new request is needed here.
    pub fn update_models(&self, peer_id: Uuid, models: Vec<String>) {
        {
            let mut state = self.state.lock().unwrap();
            let Some(slot) = state.peers.get_mut(&peer_id) else {
                return;
            };
            slot.models = models.into_iter().collect();
            let models = slot.models.clone();
            slot.downloading.retain(|m| !models.contains(m));
        }
        self.wake.notify_one();
    }

    /// The peer finished a benchmark: its speed becomes the score.
    pub fn update_benchmark(&self, peer_id: Uuid, result: BenchmarkResult) {
        if let Some(enforced) = self.enforced_model_name()
            && result.model != enforced
        {
            debug!(peer = %peer_id, model = %result.model, "ignoring benchmark for a model other than the enforced one");
            return;
        }
        let score = result.speed();
        {
            let mut state = self.state.lock().unwrap();
            let Some(slot) = state.peers.get_mut(&peer_id) else {
                return;
            };
            slot.score = Some(score);
            slot.score_model = Some(result.model.clone());
        }
        info!(peer = %peer_id, model = %result.model, backend = %result.backend, score = format!("{score:.1}"), "benchmark received");
        if let Err(e) = self.db.update_peer_score(peer_id, score, &result.model) {
            warn!("storing score failed: {e:#}");
        }
        self.wake.notify_one();
    }

    /// Number of free peers that could take a job with this model right now.
    pub fn idle_peers_for(&self, model: Option<&ModelSpec>, filter: &PeerFilter) -> usize {
        self.state
            .lock()
            .unwrap()
            .peers
            .values()
            .filter(|s| s.is_free() && s.has_model(model) && filter.may_use(s.conn.id, &s.conn.name))
            .count()
    }

    /// The valid score of a connected peer.
    pub fn peer_score(&self, peer_id: Uuid) -> Option<f64> {
        self.state.lock().unwrap().peers.get(&peer_id).and_then(|s| s.score)
    }

    /// Number of connected peers.
    pub fn peer_count(&self) -> usize {
        self.state.lock().unwrap().peers.len()
    }

    /// Status of all connected peers.
    pub fn peer_statuses(&self) -> Vec<PeerStatus> {
        let state = self.state.lock().unwrap();
        let mut list: Vec<PeerStatus> = state
            .peers
            .values()
            .map(|s| PeerStatus {
                id: s.conn.id,
                name: s.conn.name.clone(),
                accelerator: s.device.accelerator.clone(),
                backend: s.device.backend.to_string(),
                score: s.score,
                working: s.assigned.is_some(),
                models: s.models.iter().cloned().collect(),
            })
            .collect();
        list.sort_by(|a, b| b.score.unwrap_or(0.0).total_cmp(&a.score.unwrap_or(0.0)));
        list
    }

    /// Queues all parts of a job.
    pub fn submit(&self, job: Arc<Job>) {
        let mut state = self.state.lock().unwrap();
        for part in 0..job.parts.len() {
            state.queue.push_back(Arc::new(WorkItem {
                key: Uuid::new_v4(),
                job: job.clone(),
                part,
                tried: Mutex::new(HashSet::new()),
                attempts: AtomicU32::new(0),
                enqueued_at: Instant::now(),
                last_error: Mutex::new(None),
            }));
        }
        drop(state);
        self.wake.notify_one();
    }

    /// Runs the dispatcher forever.
    pub async fn run(self: Arc<Self>) {
        loop {
            self.dispatch_once();
            tokio::select! {
                () = self.wake.notified() => {}
                () = tokio::time::sleep(Duration::from_secs(1)) => {}
            }
        }
    }

    fn dispatch_once(self: &Arc<Self>) {
        let queue_timeout = Duration::from_secs(self.config.scheduling.queue_timeout_secs);
        let mut state = self.state.lock().unwrap();
        let mut index = 0;
        while index < state.queue.len() {
            let item = state.queue[index].clone();
            if item.job.is_done() {
                state.queue.remove(index);
                continue;
            }
            if item.enqueued_at.elapsed() > queue_timeout {
                state.queue.remove(index);
                let connected = state.peers.len();
                warn!(job = %item.job.id, part = item.part, connected, "no peer became available in time");
                item.job.fail(format!(
                    "no peer was able to take the job within {} seconds ({connected} peers connected)",
                    queue_timeout.as_secs()
                ));
                continue;
            }
            if let Some(reason) = Self::unsatisfiable(&state, &item) {
                state.queue.remove(index);
                warn!(job = %item.job.id, part = item.part, %reason, "requested peer cannot take the job");
                item.job.fail(reason);
                continue;
            }
            if let Some(peer_id) = Self::pick_peer(&state, &item) {
                let slot = state.peers.get_mut(&peer_id).expect("picked peer exists");
                slot.assigned = Some(item.key);
                let conn = slot.conn.clone();
                state.queue.remove(index);
                let this = self.clone();
                tokio::spawn(async move { this.run_item(item, conn).await });
                continue;
            }
            index += 1;
        }
    }

    /// A job restricted to certain peers cannot proceed once all of them declined
    /// or failed it: there is no point in waiting for the queue timeout. A listed
    /// peer that is not connected (yet) keeps the job waiting.
    fn unsatisfiable(state: &State, item: &WorkItem) -> Option<String> {
        let filter = &item.job.peers;
        if !filter.requires() {
            return None;
        }
        let tried = item.tried.lock().unwrap();
        let exhausted = filter.only.iter().all(|entry| {
            let mut matching = state
                .peers
                .values()
                .filter(|s| PeerFilter::matches(entry, s.conn.id, &s.conn.name))
                .peekable();
            matching.peek().is_some()
                && matching.all(|s| filter.excluded(s.conn.id, &s.conn.name) || tried.contains(&s.conn.id))
        });
        exhausted.then(|| {
            let mut reason = format!(
                "the requested peer ({}) could not process the job",
                filter.only.join(", ")
            );
            if let Some(error) = item.last_error.lock().unwrap().as_deref() {
                reason.push_str(": ");
                reason.push_str(error);
            }
            reason
        })
    }

    fn pick_peer(state: &State, item: &WorkItem) -> Option<Uuid> {
        let filter = &item.job.peers;
        let tried = item.tried.lock().unwrap();
        // With `prefer`, listed peers go first; everybody else as soon as none of them
        // can take the job right now (offline, busy, without the model or tried).
        if filter.prefer && !filter.only.is_empty() {
            let model = item.job.model.as_ref();
            let preferred = state.peers.values().filter(|s| {
                filter.listed(s.conn.id, &s.conn.name)
                    && !filter.excluded(s.conn.id, &s.conn.name)
                    && s.is_free()
                    && s.has_model(model)
                    && !tried.contains(&s.conn.id)
            });
            let preferred = PeerSlot::fastest(preferred, item.is_short());
            if let Some(preferred) = preferred {
                return Some(preferred.conn.id);
            }
            return Self::best(state, item, &tried, |s| !filter.excluded(s.conn.id, &s.conn.name));
        }
        Self::best(state, item, &tried, |s| filter.allows(s.conn.id, &s.conn.name))
    }

    fn best(
        state: &State,
        item: &WorkItem,
        tried: &HashSet<Uuid>,
        allowed: impl Fn(&PeerSlot) -> bool,
    ) -> Option<Uuid> {
        let model = item.job.model.as_ref();
        let able = state
            .peers
            .values()
            .filter(|s| allowed(s) && s.is_free() && s.has_model(model) && !tried.contains(&s.conn.id));
        if let Some(best) = PeerSlot::fastest(able, item.is_short()) {
            return Some(best.conn.id);
        }
        // Nobody has the model. If no connected peer has it at all, ask the best free
        // peer anyway: it declines with "model_missing" and starts the download.
        let model = model?;
        if state
            .peers
            .values()
            .any(|s| allowed(s) && (s.models.contains(&model.name) || s.downloading.contains(&model.name)))
        {
            return None;
        }
        state
            .peers
            .values()
            .filter(|s| allowed(s) && s.is_free() && !tried.contains(&s.conn.id))
            .max_by(|a, b| a.rank().total_cmp(&b.rank()))
            .map(|s| s.conn.id)
    }

    fn release(&self, peer_id: Uuid, item: &WorkItem) {
        let mut state = self.state.lock().unwrap();
        if let Some(slot) = state.peers.get_mut(&peer_id)
            && slot.assigned == Some(item.key)
        {
            slot.assigned = None;
        }
        drop(state);
        self.wake.notify_one();
    }

    /// Wakes the GPU of the peer that would get a short job now. Returns whether there is
    /// such a peer. A clearly faster one that cannot be woken gets the job anyway, so then
    /// nobody is.
    pub fn warm_up(&self, model: Option<&ModelSpec>, duration: Duration) -> bool {
        let conn = {
            let mut state = self.state.lock().unwrap();
            let free = || state.peers.values().filter(|s| s.is_free() && s.has_model(model));
            let top = free().map(PeerSlot::rank).fold(0.0, f64::max);
            let able = free().filter(|s| s.conn.can_warm_up && s.rank() * 2.0 >= top);
            let Some(id) = PeerSlot::fastest(able, true).map(|s| s.conn.id) else {
                return false;
            };
            let slot = state.peers.get_mut(&id).expect("picked peer exists");
            slot.warm_until = slot.warm_until.max(Some(Instant::now() + duration));
            slot.conn.clone()
        };
        Self::send_warm_up(&conn, model, duration)
    }

    fn send_warm_up(conn: &PeerConn, model: Option<&ModelSpec>, duration: Duration) -> bool {
        let message = ServerMessage::WarmUp {
            model: model.cloned(),
            duration_ms: duration.as_millis() as u64,
        };
        conn.tx.try_send(Outbound::Json(message)).is_ok()
    }

    /// Notes that a peer just finished an item, which also ended its warm-up, and starts
    /// the next one if configured.
    fn warm_after_job(&self, conn: &PeerConn, item: &WorkItem) {
        let keep = Duration::from_secs(self.config.scheduling.keep_warm_secs);
        let keep = (conn.can_warm_up && item.is_short() && !keep.is_zero()).then_some(keep);
        if let Some(slot) = self.state.lock().unwrap().peers.get_mut(&conn.id) {
            slot.warm_until = Some(Instant::now() + keep.unwrap_or(WARM_AFTER_JOB));
        }
        if let Some(keep) = keep {
            Self::send_warm_up(conn, item.job.model.as_ref(), keep);
        }
    }

    fn requeue(&self, item: Arc<WorkItem>) {
        self.state.lock().unwrap().queue.push_front(item);
        self.wake.notify_one();
    }

    fn mark_busy(&self, peer_id: Uuid) {
        if let Some(slot) = self.state.lock().unwrap().peers.get_mut(&peer_id) {
            slot.busy_until = Some(Instant::now() + BUSY_COOLDOWN);
        }
    }

    fn mark_downloading(&self, peer_id: Uuid, model: &str) {
        if let Some(slot) = self.state.lock().unwrap().peers.get_mut(&peer_id) {
            slot.downloading.insert(model.to_string());
        }
    }

    fn update_score_from_job(&self, peer_id: Uuid, model: Option<&str>, audio_ms: u64, processing_ms: u64) {
        if audio_ms < 5_000 || processing_ms == 0 {
            return; // Too short to say anything about speed.
        }
        let observed = audio_ms as f64 / processing_ms as f64;
        let enforced = self.enforced_model_name();
        let updated = {
            let mut state = self.state.lock().unwrap();
            let Some(slot) = state.peers.get_mut(&peer_id) else {
                return;
            };
            // Only learn from jobs that used the model the score refers to.
            let same_model = match (&enforced, model) {
                (Some(e), Some(m)) => e == m,
                (None, _) => true,
                _ => false,
            };
            if !same_model {
                return;
            }
            let score = slot.score.map_or(observed, |old| 0.8 * old + 0.2 * observed);
            slot.score = Some(score);
            if slot.conn.wants_score {
                // Only for display: when the channel is full, the next job brings a newer one.
                let _ = slot.conn.tx.try_send(Outbound::Json(ServerMessage::Score { score }));
            }
            slot.score_model.clone().map(|m| (score, m))
        };
        if let Some((score, model)) = updated
            && let Err(e) = self.db.update_peer_score(peer_id, score, &model)
        {
            warn!("storing score failed: {e:#}");
        }
    }

    fn peer_has_model(&self, peer_id: Uuid, model: Option<&ModelSpec>) -> bool {
        self.state
            .lock()
            .unwrap()
            .peers
            .get(&peer_id)
            .is_some_and(|s| s.has_model(model))
    }

    async fn run_item(self: Arc<Self>, item: Arc<WorkItem>, conn: Arc<PeerConn>) {
        let job = item.job.clone();
        let range = job.parts[item.part];
        let wire_id = Uuid::new_v4();
        let mut record = PartRecord {
            id: wire_id,
            job_id: job.id,
            peer_id: Some(conn.id),
            status: "failed",
            audio_ms: range.audio_ms(),
            offer_ms: None,
            transfer_ms: None,
            processing_ms: None,
            first_segment_ms: None,
            error: None,
        };

        let mut transfer = match Transfer::open(&conn, wire_id) {
            Ok(transfer) => transfer,
            Err(e) => {
                self.item_failed(&item, &conn, record, e.to_string(), true);
                return;
            }
        };
        // Audio that fits into one frame does not wait for the answer. A peer that declines
        // skips it, and one without the model is going to decline.
        let audio = &job.pcm[range.start_sample..range.end_sample];
        let early =
            std::mem::size_of_val(audio) <= AUDIO_CHUNK_SIZE && self.peer_has_model(conn.id, job.model.as_ref());
        let early_audio = if early {
            match transfer.messages(audio).collect() {
                Ok(messages) => messages,
                Err(e) => {
                    conn.unregister(wire_id);
                    self.item_failed(&item, &conn, record, e.to_string(), true);
                    return;
                }
            }
        } else {
            Vec::new()
        };

        // 1. Offer: "are you there and free?"
        let offer_started = Instant::now();
        let offer = ServerMessage::Offer {
            job_id: wire_id,
            model: job.model.clone(),
            language: job.language.clone(),
            translate: job.translate,
            audio_ms: range.audio_ms(),
        };
        let timeout = Duration::from_secs(self.config.scheduling.offer_timeout_secs);
        let answer = conn.offer(offer, early_audio, wire_id, timeout).await;
        record.offer_ms = Some(offer_started.elapsed().as_millis() as u64);

        match answer {
            Some(OfferAnswer { accept: true, .. }) => {}
            Some(OfferAnswer { reason, .. }) => {
                let reason = reason.unwrap_or_default();
                debug!(peer = %conn.name, %reason, "offer declined");
                conn.unregister(wire_id);
                if reason == DECLINE_MODEL_MISSING {
                    if let Some(model) = &job.model {
                        self.mark_downloading(conn.id, &model.name);
                    }
                } else if reason == DECLINE_BUSY {
                    // Busy is temporary (benchmark, another server's view): ask again soon.
                    self.mark_busy(conn.id);
                } else {
                    item.tried.lock().unwrap().insert(conn.id);
                }
                *item.last_error.lock().unwrap() = Some(format!("{} declined the job ({reason})", conn.name));
                record.status = "declined";
                record.error = Some(reason);
                self.finish_record(record);
                self.release(conn.id, &item);
                self.requeue(item);
                return;
            }
            None => {
                info!(peer = %conn.name, "peer did not answer the offer in time");
                conn.unregister(wire_id);
                // It may still accept: then it must not start, nor wait for audio.
                let _ = conn
                    .tx
                    .try_send(Outbound::Json(ServerMessage::Cancel { job_id: wire_id }));
                *item.last_error.lock().unwrap() = Some(format!("{} did not answer the offer in time", conn.name));
                if job.peers.requires() {
                    // A slow answer is no refusal: ask the required peer again after a pause.
                    self.mark_busy(conn.id);
                } else {
                    item.tried.lock().unwrap().insert(conn.id);
                }
                record.status = "offer_timeout";
                self.finish_record(record);
                self.release(conn.id, &item);
                self.requeue(item);
                return;
            }
        }
        if job.is_done() {
            conn.unregister(wire_id);
            let _ = conn
                .tx
                .try_send(Outbound::Json(ServerMessage::Cancel { job_id: wire_id }));
            self.release(conn.id, &item);
            return;
        }
        job.mark_assigned(item.part, &conn.name);
        info!(job = %job.id, part = item.part, peer = %conn.name, audio_ms = range.audio_ms(), "job part assigned");

        // 2. Encrypt the audio for this peer and stream it.
        let sent = if early {
            record.transfer_ms = Some(0);
            Ok(())
        } else {
            let transfer_started = Instant::now();
            let sent = Self::send_audio(&job, &conn, &transfer, audio).await;
            record.transfer_ms = Some(transfer_started.elapsed().as_millis() as u64);
            sent
        };
        let outcome = match sent {
            Ok(()) => {
                self.wait_for_result(&item, &conn, wire_id, range, &mut transfer.events)
                    .await
            }
            Err(e) => Err(e),
        };

        conn.unregister(wire_id);
        match outcome {
            Ok(result) => {
                record.status = "done";
                record.processing_ms = Some(result.processing_ms);
                record.first_segment_ms = result.first_segment_ms;
                let processing_ms = result.processing_ms;
                let queue = offer_started.duration_since(job.created);
                job.timings
                    .lock()
                    .unwrap()
                    .include(Timings::of_part(queue, offer_started.elapsed(), &result));
                // The caller first, the bookkeeping afterwards.
                job.complete_part(item.part, result);
                self.warm_after_job(&conn, &item);
                self.release(conn.id, &item);
                self.finish_record(record);
                self.update_score_from_job(
                    conn.id,
                    job.model.as_ref().map(|m| m.name.as_str()),
                    range.audio_ms(),
                    processing_ms,
                );
            }
            Err(ItemFailure::Cancelled) => {
                record.status = "cancelled";
                self.finish_record(record);
                self.release(conn.id, &item);
            }
            Err(ItemFailure::Failed { error, retryable }) => {
                self.item_failed(&item, &conn, record, error, retryable);
            }
        }
    }

    /// Hands a failed item to another attempt, or fails its job.
    fn item_failed(
        &self,
        item: &Arc<WorkItem>,
        conn: &PeerConn,
        mut record: PartRecord,
        error: String,
        retryable: bool,
    ) {
        let job = &item.job;
        warn!(job = %job.id, part = item.part, peer = %conn.name, %error, retryable, "job part failed");
        record.error = Some(error.clone());
        self.finish_record(record);
        let attempts = item.attempts.fetch_add(1, Ordering::SeqCst) + 1;
        let retry = retryable && attempts < self.config.scheduling.max_attempts;
        // A required peer gets its retries too; others move on to the next peer.
        if !(retry && job.peers.requires()) {
            item.tried.lock().unwrap().insert(conn.id);
        }
        *item.last_error.lock().unwrap() = Some(format!("{} failed: {error}", conn.name));
        self.release(conn.id, item);
        if retry {
            self.requeue(item.clone());
        } else {
            job.fail(format!("transcription failed: {error}"));
        }
    }

    /// Streams the audio of an accepted job.
    async fn send_audio(job: &Job, conn: &PeerConn, transfer: &Transfer, audio: &[i16]) -> Result<(), ItemFailure> {
        for message in transfer.messages(audio) {
            let message = message.map_err(|e| ItemFailure::Failed {
                error: e.to_string(),
                retryable: true,
            })?;
            tokio::select! {
                sent = conn.tx.send(message) => sent.map_err(|_| ItemFailure::disconnected())?,
                () = job.cancel.cancelled() => return Err(ItemFailure::Cancelled),
            }
        }
        Ok(())
    }

    async fn wait_for_result(
        &self,
        item: &WorkItem,
        conn: &PeerConn,
        wire_id: Uuid,
        range: PartRange,
        events: &mut mpsc::UnboundedReceiver<PartEvent>,
    ) -> Result<TranscriptResult, ItemFailure> {
        let job = &item.job;
        // 3. Wait for live segments and the result.
        let limit = Duration::from_secs_f64(
            (range.audio_ms() as f64 / 1000.0 * self.config.scheduling.job_timeout_factor).max(120.0),
        );
        let deadline = tokio::time::Instant::now() + limit;
        loop {
            tokio::select! {
                event = events.recv() => match event {
                    Some(PartEvent::Segment(segment)) => job.emit_segment(item.part, segment),
                    Some(PartEvent::Finished(result)) => return Ok(result),
                    Some(PartEvent::Failed { error, retryable }) => return Err(ItemFailure::Failed { error, retryable }),
                    None => return Err(ItemFailure::disconnected()),
                },
                () = conn.closed.cancelled() => return Err(ItemFailure::disconnected()),
                () = job.cancel.cancelled() => {
                    let _ = conn.tx.try_send(Outbound::Json(ServerMessage::Cancel { job_id: wire_id }));
                    return Err(ItemFailure::Cancelled);
                }
                () = tokio::time::sleep_until(deadline) => {
                    let _ = conn.tx.try_send(Outbound::Json(ServerMessage::Cancel { job_id: wire_id }));
                    return Err(ItemFailure::Failed {
                        error: format!("peer did not finish within {} seconds", limit.as_secs()),
                        retryable: true,
                    });
                }
            }
        }
    }

    /// Stores the statistics of a part without making anybody wait for the disk.
    fn finish_record(&self, record: PartRecord) {
        let db = self.db.clone();
        tokio::task::spawn_blocking(move || {
            if let Err(e) = db.record_part(&record) {
                warn!("storing job part statistics failed: {e:#}");
            }
        });
    }
}

/// The encrypted channel for one item, registered with the peer's connection.
struct Transfer {
    wire_id: Uuid,
    ephemeral: [u8; 32],
    keys: Arc<SessionKeys>,
    events: mpsc::UnboundedReceiver<PartEvent>,
}

impl Transfer {
    fn open(conn: &PeerConn, wire_id: Uuid) -> Result<Self, crypto::CryptoError> {
        let (ephemeral, keys) = crypto::create_session(conn.public_key, wire_id)?;
        let keys = Arc::new(keys);
        let (events_tx, events) = mpsc::unbounded_channel();
        conn.register(
            wire_id,
            Arc::new(ActiveJob {
                keys: keys.clone(),
                last_seq: Mutex::new(None),
                events: events_tx,
            }),
        );
        Ok(Self {
            wire_id,
            ephemeral,
            keys,
            events,
        })
    }

    /// The header and the encrypted chunks, each sealed when it is asked for.
    fn messages<'a>(&'a self, audio: &'a [i16]) -> impl Iterator<Item = Result<Outbound, crypto::CryptoError>> + 'a {
        let chunks = audio.chunks(AUDIO_CHUNK_SIZE / size_of::<i16>());
        let count = chunks.len();
        let header = Outbound::Json(ServerMessage::Audio {
            job_id: self.wire_id,
            ephemeral_public_key: crypto::encode_key(&self.ephemeral),
            chunk_count: count as u32,
            sample_count: audio.len() as u64,
        });
        let frames = chunks.enumerate().map(move |(seq, chunk)| {
            let last = seq + 1 == count;
            let plain = zeroize::Zeroizing::new(pcm_to_bytes(chunk));
            let ciphertext = self.keys.seal_audio(seq as u32, last, &plain)?;
            let frame = AudioChunk {
                job_id: self.wire_id,
                seq: seq as u32,
                last,
                ciphertext,
            };
            Ok(Outbound::Binary(frame.encode()))
        });
        std::iter::once(Ok(header)).chain(frames)
    }
}

enum ItemFailure {
    Cancelled,
    Failed { error: String, retryable: bool },
}

impl ItemFailure {
    fn disconnected() -> Self {
        Self::Failed {
            error: "peer disconnected".into(),
            retryable: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use verbarelay_protocol::crypto::PeerKeypair;
    use verbarelay_protocol::frames::bytes_to_pcm;
    use verbarelay_protocol::messages::Backend;

    fn test_config() -> Arc<ServerConfig> {
        let mut config: ServerConfig = toml::from_str(crate::config::EXAMPLE_CONFIG).unwrap();
        config.models.default = "tiny".into();
        config.scheduling.offer_timeout_secs = 1;
        Arc::new(config)
    }

    fn device() -> DeviceInfo {
        DeviceInfo {
            hostname: "test".into(),
            os: "linux".into(),
            arch: "x86_64".into(),
            cpu_name: "cpu".into(),
            cpu_threads: 8,
            memory_total: 0,
            gpus: vec![],
            backend: Backend::Cpu,
            accelerator: "cpu".into(),
        }
    }

    /// A fake peer that answers offers and returns the number of samples it received as text.
    fn spawn_fake_peer(
        scheduler: &Arc<Scheduler>,
        score: f64,
        accept: bool,
    ) -> (Arc<PeerConn>, tokio::task::JoinHandle<u32>) {
        let keys = PeerKeypair::generate();
        let (tx, mut rx) = mpsc::channel(64);
        let conn = Arc::new(PeerConn::new(
            Uuid::new_v4(),
            format!("peer-{score}"),
            keys.public_bytes(),
            tx,
        ));
        scheduler.add_peer(
            conn.clone(),
            device(),
            vec!["tiny".into()],
            false,
            Some(score),
            Some("tiny".into()),
        );
        let peer = conn.clone();
        let handle = tokio::spawn(async move {
            let mut jobs_done = 0;
            let mut session: Option<(Uuid, SessionKeys, Vec<u8>)> = None;
            while let Some(msg) = rx.recv().await {
                match msg {
                    Outbound::Json(ServerMessage::Offer { job_id, .. }) => {
                        peer.resolve_offer(
                            job_id,
                            OfferAnswer {
                                accept,
                                reason: (!accept).then(|| "declined".into()),
                            },
                        );
                    }
                    Outbound::Json(ServerMessage::Audio {
                        job_id,
                        ephemeral_public_key,
                        ..
                    }) => {
                        let eph = crypto::decode_key(&ephemeral_public_key).unwrap();
                        session = Some((job_id, keys.open_session(eph, job_id).unwrap(), Vec::new()));
                    }
                    Outbound::Binary(frame) => {
                        let chunk = AudioChunk::decode(&frame).unwrap();
                        let (job_id, keys, buf) = session.as_mut().unwrap();
                        buf.extend(keys.open_audio(chunk.seq, chunk.last, &chunk.ciphertext).unwrap());
                        if chunk.last {
                            let samples = bytes_to_pcm(buf).len();
                            let segment = Segment {
                                start_ms: 0,
                                end_ms: 1000,
                                text: format!("{samples}"),
                            };
                            let sealed = keys
                                .seal_result(0, false, &serde_json::to_vec(&segment).unwrap())
                                .unwrap();
                            peer.handle_segment(*job_id, 0, &verbarelay_protocol::messages::encode_sealed(&sealed))
                                .unwrap();
                            let result = TranscriptResult {
                                language: "en".into(),
                                segments: vec![segment],
                                processing_ms: 10,
                                first_segment_ms: Some(5),
                                peer_ms: Some(12),
                            };
                            let sealed = keys
                                .seal_result(1, true, &serde_json::to_vec(&result).unwrap())
                                .unwrap();
                            peer.handle_finished(*job_id, 1, &verbarelay_protocol::messages::encode_sealed(&sealed))
                                .unwrap();
                            jobs_done += 1;
                        }
                    }
                    Outbound::Close => break,
                    _ => {}
                }
            }
            jobs_done
        });
        (conn, handle)
    }

    #[tokio::test]
    async fn highest_score_gets_the_job_and_results_are_encrypted_end_to_end() {
        let db = Arc::new(Db::open_in_memory().unwrap());
        let scheduler = Scheduler::new(test_config(), db);
        tokio::spawn(scheduler.clone().run());

        let (slow, slow_handle) = spawn_fake_peer(&scheduler, 2.0, true);
        let (fast, fast_handle) = spawn_fake_peer(&scheduler, 20.0, true);

        let pcm = vec![1i16; 16_000 * 3];
        let handle = Job::create(
            verbarelay_protocol::models::find("tiny"),
            None,
            false,
            pcm,
            &[],
            PeerFilter::default(),
        );
        scheduler.submit(handle.job.clone());
        let results = tokio::time::timeout(Duration::from_secs(5), handle.outcome)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(results[0].segments[0].text, "48000");

        let _ = slow.tx.send(Outbound::Close).await;
        let _ = fast.tx.send(Outbound::Close).await;
        assert_eq!(fast_handle.await.unwrap(), 1);
        assert_eq!(slow_handle.await.unwrap(), 0);
    }

    async fn run_filtered(scheduler: &Arc<Scheduler>, filter: PeerFilter) -> Outcome {
        let pcm = vec![1i16; 16_000 * 3];
        let handle = Job::create(verbarelay_protocol::models::find("tiny"), None, false, pcm, &[], filter);
        scheduler.submit(handle.job.clone());
        tokio::time::timeout(Duration::from_secs(5), handle.outcome)
            .await
            .unwrap()
            .unwrap()
    }

    #[tokio::test]
    async fn restricted_jobs_only_run_on_the_requested_peer() {
        let db = Arc::new(Db::open_in_memory().unwrap());
        let scheduler = Scheduler::new(test_config(), db);
        tokio::spawn(scheduler.clone().run());
        let (slow, slow_handle) = spawn_fake_peer(&scheduler, 2.0, true);
        let (fast, fast_handle) = spawn_fake_peer(&scheduler, 20.0, true);

        let only_slow = PeerFilter {
            only: vec![slow.name.clone()],
            ..PeerFilter::default()
        };
        run_filtered(&scheduler, only_slow).await.unwrap();
        let exclude_fast = PeerFilter {
            exclude: vec![fast.id.to_string()],
            ..PeerFilter::default()
        };
        run_filtered(&scheduler, exclude_fast).await.unwrap();

        let _ = slow.tx.send(Outbound::Close).await;
        let _ = fast.tx.send(Outbound::Close).await;
        assert_eq!(slow_handle.await.unwrap(), 2);
        assert_eq!(fast_handle.await.unwrap(), 0);
    }

    #[tokio::test]
    async fn required_peer_that_declines_fails_the_job_without_using_others() {
        let db = Arc::new(Db::open_in_memory().unwrap());
        let scheduler = Scheduler::new(test_config(), db);
        tokio::spawn(scheduler.clone().run());
        let (grumpy, _) = spawn_fake_peer(&scheduler, 1.0, false);
        let (good, good_handle) = spawn_fake_peer(&scheduler, 50.0, true);

        let require = PeerFilter {
            only: vec![grumpy.name.clone()],
            ..PeerFilter::default()
        };
        let err = run_filtered(&scheduler, require).await.unwrap_err();
        assert!(err.contains("requested peer"), "{err}");

        // `prefer` falls back to the other peer once the preferred one declined.
        let prefer = PeerFilter {
            only: vec![grumpy.name.clone()],
            prefer: true,
            ..PeerFilter::default()
        };
        run_filtered(&scheduler, prefer).await.unwrap();
        let _ = good.tx.send(Outbound::Close).await;
        assert_eq!(good_handle.await.unwrap(), 1);
    }

    #[tokio::test]
    async fn required_peers_that_are_not_connected_keep_the_job_waiting() {
        let mut config = (*test_config()).clone();
        config.scheduling.queue_timeout_secs = 2;
        let scheduler = Scheduler::new(Arc::new(config), Arc::new(Db::open_in_memory().unwrap()));
        tokio::spawn(scheduler.clone().run());
        let (grumpy, _) = spawn_fake_peer(&scheduler, 1.0, false);

        let require = PeerFilter {
            only: vec![grumpy.name.clone(), "reconnecting-peer".into()],
            ..PeerFilter::default()
        };
        let err = run_filtered(&scheduler, require).await.unwrap_err();
        assert!(err.contains("within 2 seconds"), "{err}");
    }

    #[tokio::test]
    async fn required_peer_gets_retries_and_the_caller_sees_why_it_failed() {
        let mut config = (*test_config()).clone();
        config.scheduling.max_attempts = 2;
        let scheduler = Scheduler::new(Arc::new(config), Arc::new(Db::open_in_memory().unwrap()));
        tokio::spawn(scheduler.clone().run());
        let (tx, mut rx) = mpsc::channel(64);
        let conn = Arc::new(PeerConn::new(
            Uuid::new_v4(),
            "flaky".into(),
            PeerKeypair::generate().public_bytes(),
            tx,
        ));
        scheduler.add_peer(
            conn.clone(),
            device(),
            vec!["tiny".into()],
            false,
            Some(1.0),
            Some("tiny".into()),
        );
        let offers = Arc::new(AtomicU32::new(0));
        let (peer, counter) = (conn.clone(), offers.clone());
        tokio::spawn(async move {
            while let Some(msg) = rx.recv().await {
                if let Outbound::Json(ServerMessage::Offer { job_id, .. }) = msg {
                    counter.fetch_add(1, Ordering::SeqCst);
                    peer.resolve_offer(
                        job_id,
                        OfferAnswer {
                            accept: true,
                            reason: None,
                        },
                    );
                    let peer = peer.clone();
                    tokio::spawn(async move {
                        tokio::time::sleep(Duration::from_millis(200)).await;
                        if let Some(job) = peer.active.lock().unwrap().values().next() {
                            let _ = job.events.send(PartEvent::Failed {
                                error: "connection lost".into(),
                                retryable: true,
                            });
                        }
                    });
                }
            }
        });

        let require = PeerFilter {
            only: vec!["flaky".into()],
            ..PeerFilter::default()
        };
        let err = run_filtered(&scheduler, require).await.unwrap_err();
        assert!(err.contains("connection lost"), "{err}");
        assert_eq!(offers.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn declining_required_peer_reason_reaches_the_caller() {
        let db = Arc::new(Db::open_in_memory().unwrap());
        let scheduler = Scheduler::new(test_config(), db);
        tokio::spawn(scheduler.clone().run());
        let (grumpy, _) = spawn_fake_peer(&scheduler, 1.0, false);
        let require = PeerFilter {
            only: vec![grumpy.name.clone()],
            ..PeerFilter::default()
        };
        let err = run_filtered(&scheduler, require).await.unwrap_err();
        assert!(err.contains("declined the job (declined)"), "{err}");
    }

    #[tokio::test]
    async fn idle_peer_count_includes_the_prefer_fallback() {
        let scheduler = Scheduler::new(test_config(), Arc::new(Db::open_in_memory().unwrap()));
        let (a, _) = spawn_fake_peer(&scheduler, 1.0, true);
        let (b, _) = spawn_fake_peer(&scheduler, 2.0, true);
        let _ = spawn_fake_peer(&scheduler, 3.0, true);
        let model = verbarelay_protocol::models::find("tiny");
        let require = PeerFilter {
            only: vec!["offline-box".into()],
            exclude: vec![a.name.clone()],
            ..PeerFilter::default()
        };
        assert_eq!(scheduler.idle_peers_for(model.as_ref(), &require), 0);
        let prefer = PeerFilter {
            prefer: true,
            ..require
        };
        assert_eq!(scheduler.idle_peers_for(model.as_ref(), &prefer), 2);
        let only_b = PeerFilter {
            only: vec![b.name.clone()],
            ..PeerFilter::default()
        };
        assert_eq!(scheduler.idle_peers_for(model.as_ref(), &only_b), 1);
    }

    #[tokio::test]
    async fn preferred_peer_that_is_busy_falls_back_to_a_free_peer() {
        let db = Arc::new(Db::open_in_memory().unwrap());
        let scheduler = Scheduler::new(test_config(), db);
        tokio::spawn(scheduler.clone().run());
        let (preferred, preferred_handle) = spawn_fake_peer(&scheduler, 50.0, true);
        let (other, other_handle) = spawn_fake_peer(&scheduler, 1.0, true);
        scheduler
            .state
            .lock()
            .unwrap()
            .peers
            .get_mut(&preferred.id)
            .unwrap()
            .busy = true;

        let prefer = PeerFilter {
            only: vec![preferred.name.clone()],
            prefer: true,
            ..PeerFilter::default()
        };
        run_filtered(&scheduler, prefer).await.unwrap();

        let _ = preferred.tx.send(Outbound::Close).await;
        let _ = other.tx.send(Outbound::Close).await;
        assert_eq!(preferred_handle.await.unwrap(), 0);
        assert_eq!(other_handle.await.unwrap(), 1);
    }

    #[tokio::test]
    async fn declined_offers_move_to_the_next_peer_and_parts_get_offsets() {
        let db = Arc::new(Db::open_in_memory().unwrap());
        let scheduler = Scheduler::new(test_config(), db);
        tokio::spawn(scheduler.clone().run());

        let (_grumpy, _) = spawn_fake_peer(&scheduler, 50.0, false);
        let (_a, _) = spawn_fake_peer(&scheduler, 10.0, true);
        let (_b, _) = spawn_fake_peer(&scheduler, 9.0, true);

        let pcm = vec![1i16; 16_000 * 10];
        let mut handle = Job::create(
            verbarelay_protocol::models::find("tiny"),
            None,
            false,
            pcm,
            &[16_000 * 4],
            PeerFilter::default(),
        );
        scheduler.submit(handle.job.clone());
        let results = tokio::time::timeout(Duration::from_secs(5), handle.outcome)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].segments[0].text, "64000");
        assert_eq!(results[1].segments[0].text, "96000");
        assert_eq!(
            results[1].segments[0].start_ms, 4000,
            "second part is shifted by its offset"
        );

        let mut assigned = 0;
        while let Ok(event) = handle.events.try_recv() {
            if let JobEvent::Assigned { peer, .. } = event {
                assert_ne!(peer, "peer-50");
                assigned += 1;
            }
        }
        assert_eq!(assigned, 2);
    }

    #[tokio::test]
    async fn busy_peers_are_asked_again() {
        let db = Arc::new(Db::open_in_memory().unwrap());
        let scheduler = Scheduler::new(test_config(), db);
        tokio::spawn(scheduler.clone().run());
        // The only peer declines with "busy" first and accepts afterwards.
        let keys = PeerKeypair::generate();
        let (tx, mut rx) = mpsc::channel(64);
        let conn = Arc::new(PeerConn::new(Uuid::new_v4(), "moody".into(), keys.public_bytes(), tx));
        scheduler.add_peer(
            conn.clone(),
            device(),
            vec!["tiny".into()],
            false,
            Some(1.0),
            Some("tiny".into()),
        );
        let peer = conn.clone();
        tokio::spawn(async move {
            let mut offers = 0;
            while let Some(msg) = rx.recv().await {
                if let Outbound::Json(ServerMessage::Offer { job_id, .. }) = msg {
                    offers += 1;
                    if offers == 1 {
                        peer.resolve_offer(
                            job_id,
                            OfferAnswer {
                                accept: false,
                                reason: Some(DECLINE_BUSY.into()),
                            },
                        );
                    } else {
                        peer.resolve_offer(
                            job_id,
                            OfferAnswer {
                                accept: true,
                                reason: None,
                            },
                        );
                        let failure = PartEvent::Failed {
                            error: "done testing".into(),
                            retryable: false,
                        };
                        // Give the scheduler a moment to register the job, then end it.
                        let peer = peer.clone();
                        tokio::spawn(async move {
                            tokio::time::sleep(Duration::from_millis(200)).await;
                            if let Some(job) = peer.active.lock().unwrap().values().next() {
                                let _ = job.events.send(failure);
                            }
                        });
                    }
                }
            }
        });
        let handle = Job::create(
            verbarelay_protocol::models::find("tiny"),
            None,
            false,
            vec![0; 16_000],
            &[],
            PeerFilter::default(),
        );
        scheduler.submit(handle.job.clone());
        let outcome = tokio::time::timeout(Duration::from_secs(10), handle.outcome)
            .await
            .unwrap()
            .unwrap();
        // Reached the second offer: the job ran (and was failed on purpose).
        assert!(outcome.unwrap_err().contains("done testing"));
    }

    #[test]
    fn timings_split_the_wait_for_a_peer() {
        let ms = Duration::from_millis;
        let mut result = TranscriptResult {
            language: "de".into(),
            segments: vec![],
            processing_ms: 80,
            first_segment_ms: None,
            peer_ms: Some(85),
        };
        let part = Timings::of_part(ms(2), ms(100), &result);
        assert_eq!((part.queue, part.network), (ms(2), ms(15)));
        assert_eq!((part.peer, part.engine), (ms(5), ms(80)));

        result.peer_ms = None;
        let old_peer = Timings::of_part(ms(2), ms(100), &result);
        assert_eq!((old_peer.network, old_peer.peer), (ms(20), ms(0)));

        let mut total = part;
        total.include(old_peer);
        assert_eq!((total.network, total.peer), (ms(20), ms(5)));
    }

    #[tokio::test]
    async fn peers_learn_their_stored_and_refined_score() {
        let scheduler = Scheduler::new(test_config(), Arc::new(Db::open_in_memory().unwrap()));
        for wants_score in [true, false] {
            let (tx, mut rx) = mpsc::channel(4);
            let mut conn = PeerConn::new(Uuid::new_v4(), "p".into(), PeerKeypair::generate().public_bytes(), tx);
            conn.wants_score = wants_score;
            let conn = Arc::new(conn);
            let benchmark = scheduler.add_peer(
                conn.clone(),
                device(),
                vec!["tiny".into()],
                false,
                Some(10.0),
                Some("tiny".into()),
            );
            assert!(benchmark.is_none());
            assert_eq!(scheduler.peer_score(conn.id), Some(10.0));

            scheduler.update_score_from_job(conn.id, Some("tiny"), 20_000, 1_000);
            assert_eq!(scheduler.peer_score(conn.id), Some(12.0));
            match rx.try_recv() {
                Ok(Outbound::Json(ServerMessage::Score { score })) => assert!(wants_score && score == 12.0),
                Ok(_) => panic!("unexpected message"),
                Err(_) => assert!(!wants_score),
            }
        }
    }

    /// A peer whose messages the test reads and answers itself.
    fn manual_peer(scheduler: &Arc<Scheduler>, name: &str, score: f64) -> (Arc<PeerConn>, mpsc::Receiver<Outbound>) {
        let (tx, rx) = mpsc::channel(64);
        let mut conn = PeerConn::new(Uuid::new_v4(), name.into(), PeerKeypair::generate().public_bytes(), tx);
        conn.can_warm_up = !name.starts_with("old");
        let conn = Arc::new(conn);
        scheduler.add_peer(
            conn.clone(),
            device(),
            vec!["tiny".into()],
            false,
            Some(score),
            Some("tiny".into()),
        );
        (conn, rx)
    }

    async fn next(rx: &mut mpsc::Receiver<Outbound>) -> Outbound {
        tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("a message in time")
            .expect("an open connection")
    }

    fn tiny_job(samples: usize) -> JobHandle {
        Job::create(
            verbarelay_protocol::models::find("tiny"),
            None,
            false,
            vec![1; samples],
            &[],
            PeerFilter::default(),
        )
    }

    #[tokio::test]
    async fn short_audio_follows_the_offer_and_long_audio_waits_for_the_answer() {
        let scheduler = Scheduler::new(test_config(), Arc::new(Db::open_in_memory().unwrap()));
        tokio::spawn(scheduler.clone().run());
        let (_conn, mut rx) = manual_peer(&scheduler, "quiet", 1.0);

        let short = tiny_job(16_000);
        scheduler.submit(short.job.clone());
        assert!(matches!(
            next(&mut rx).await,
            Outbound::Json(ServerMessage::Offer { .. })
        ));
        assert!(matches!(
            next(&mut rx).await,
            Outbound::Json(ServerMessage::Audio { .. })
        ));
        assert!(matches!(next(&mut rx).await, Outbound::Binary(_)));
        short.job.fail("enough".into());
        drop((rx, short));

        let (_conn, mut rx) = manual_peer(&scheduler, "quiet too", 2.0);
        let long = tiny_job(AUDIO_CHUNK_SIZE / 2 + 1);
        scheduler.submit(long.job.clone());
        assert!(matches!(
            next(&mut rx).await,
            Outbound::Json(ServerMessage::Offer { .. })
        ));
        assert!(rx.try_recv().is_err(), "no audio before the peer accepted");
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(rx.try_recv().is_err(), "no audio before the peer accepted");
    }

    #[tokio::test]
    async fn a_peer_that_misses_the_offer_timeout_is_told_to_drop_the_job() {
        let scheduler = Scheduler::new(test_config(), Arc::new(Db::open_in_memory().unwrap()));
        tokio::spawn(scheduler.clone().run());
        let (conn, mut rx) = manual_peer(&scheduler, "asleep", 50.0);
        let (_other, _) = spawn_fake_peer(&scheduler, 1.0, true);

        let handle = tiny_job(16_000);
        scheduler.submit(handle.job.clone());
        let Outbound::Json(ServerMessage::Offer { job_id: offered, .. }) = next(&mut rx).await else {
            panic!("expected an offer");
        };
        // Audio header and audio.
        next(&mut rx).await;
        next(&mut rx).await;
        let Outbound::Json(ServerMessage::Cancel { job_id }) = next(&mut rx).await else {
            panic!("expected a cancellation");
        };
        assert_eq!(job_id, offered);
        assert!(conn.active.lock().unwrap().is_empty());
        let results = handle.outcome.await.unwrap().unwrap();
        assert_eq!(results[0].segments[0].text, "16000", "the next peer did the job");
    }

    #[tokio::test]
    async fn an_announced_short_job_goes_to_the_peer_that_was_woken() {
        let scheduler = Scheduler::new(test_config(), Arc::new(Db::open_in_memory().unwrap()));
        let model = verbarelay_protocol::models::find("tiny");
        let half_minute = Duration::from_secs(30);
        assert!(!scheduler.warm_up(model.as_ref(), half_minute), "nobody is connected");

        let (_old, mut old_rx) = manual_peer(&scheduler, "old and fastest", 14.0);
        assert!(
            !scheduler.warm_up(model.as_ref(), half_minute),
            "it does not know the message"
        );
        let (_slow, mut slow_rx) = manual_peer(&scheduler, "cpu", 1.0);
        assert!(
            !scheduler.warm_up(model.as_ref(), half_minute),
            "a much slower peer would not get the job"
        );
        let (_new, mut new_rx) = manual_peer(&scheduler, "new", 13.0);
        assert!(scheduler.warm_up(model.as_ref(), half_minute));
        assert!(matches!(
            next(&mut new_rx).await,
            Outbound::Json(ServerMessage::WarmUp { duration_ms: 30_000, model: Some(m) }) if m.name == "tiny"
        ));

        tokio::spawn(scheduler.clone().run());
        let short = tiny_job(16_000);
        scheduler.submit(short.job.clone());
        assert!(matches!(
            next(&mut new_rx).await,
            Outbound::Json(ServerMessage::Offer { .. })
        ));
        // Speed matters more for a long recording.
        let long = tiny_job(16_000 * 31);
        scheduler.submit(long.job.clone());
        assert!(matches!(
            next(&mut old_rx).await,
            Outbound::Json(ServerMessage::Offer { .. })
        ));
        assert!(slow_rx.try_recv().is_err());
    }

    #[tokio::test]
    async fn a_peer_is_kept_warm_after_a_short_job_if_configured() {
        for (keep_warm_secs, audio_secs, expected) in [(20, 1, true), (20, 31, false), (0, 1, false)] {
            let mut config = (*test_config()).clone();
            config.scheduling.keep_warm_secs = keep_warm_secs;
            let scheduler = Scheduler::new(Arc::new(config), Arc::new(Db::open_in_memory().unwrap()));
            let (conn, mut rx) = manual_peer(&scheduler, "new", 1.0);
            let handle = tiny_job(16_000 * audio_secs);
            let item = WorkItem {
                key: Uuid::new_v4(),
                job: handle.job.clone(),
                part: 0,
                tried: Mutex::new(HashSet::new()),
                attempts: AtomicU32::new(0),
                enqueued_at: Instant::now(),
                last_error: Mutex::new(None),
            };
            scheduler.warm_after_job(&conn, &item);
            let sent = matches!(
                rx.try_recv(),
                Ok(Outbound::Json(ServerMessage::WarmUp {
                    duration_ms: 20_000,
                    ..
                }))
            );
            assert_eq!(sent, expected, "keep {keep_warm_secs}, audio {audio_secs}");
        }
    }

    #[tokio::test]
    async fn queue_timeout_fails_the_job() {
        let mut config = (*test_config()).clone();
        config.scheduling.queue_timeout_secs = 0;
        let scheduler = Scheduler::new(Arc::new(config), Arc::new(Db::open_in_memory().unwrap()));
        tokio::spawn(scheduler.clone().run());
        let handle = Job::create(None, None, false, vec![0; 16_000], &[], PeerFilter::default());
        scheduler.submit(handle.job.clone());
        let outcome = tokio::time::timeout(Duration::from_secs(5), handle.outcome)
            .await
            .unwrap()
            .unwrap();
        assert!(outcome.unwrap_err().contains("no peer"));
    }
}
