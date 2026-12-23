//! The transcription API for callers that submit audio.
//!
//! `POST /api/v1/transcriptions` (multipart/form-data, `Authorization: Bearer <api token>`)
//!
//! | field     | meaning                                                         |
//! |-----------|-----------------------------------------------------------------|
//! | file      | the audio file (required)                                       |
//! | model     | model override (only if the server allows it)                   |
//! | language  | language code such as "de", or "auto" (default)                 |
//! | translate | "true" to translate into English                                |
//! | format    | json (default), text, srt or vtt                                |
//! | stream    | "true" for Server-Sent Events with live segments                |
//! | split     | "false" to never split the recording across peers               |
//! | peer      | peer id or name (comma separated or repeated) that must be used |
//! | peer_mode | "require" (default) or "prefer" (fall back to other peers)      |
//! | exclude_peer | peer id or name that must never be used (repeatable)         |
//!
//! The peer fields only work with `[api] allow_peer_selection = true`. A peer whose
//! name contains a comma can only be selected with `peer` by its id.
//!
//! `POST /api/v1/warmup` announces a short recording; see [`warm_up`].
//!
//! A `VerbaRelay-Job-Id: <uuid>` header keeps the job when the caller disconnects; see
//! [`crate::kept`] for that and for `GET /api/v1/transcriptions/{id}` and `.../events`.

use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Json;
use axum::body::{Body, Bytes};
use axum::extract::{Multipart, Path, Query, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::StreamExt;
use tokio_stream::wrappers::ReceiverStream;
use tracing::{info, warn};
use uuid::Uuid;
use verbarelay_protocol::models::ModelSpec;
use verbarelay_protocol::transcript::TranscriptResult;

use crate::app::{ApiError, SharedState};
use crate::audio;
use crate::auth;
use crate::db::JobRecord;
use crate::formats::{FinalTranscript, OutputFormat};
use crate::kept::{self, KeptJob};
use crate::scheduler::{Job, JobEvent, JobHandle, PeerFilter, Timings};

pub(crate) const SERVER_TIMING: HeaderName = HeaderName::from_static("server-timing");

/// `GET /api/v1/health`: liveness probe without details.
pub async fn health(State(app): State<SharedState>) -> Json<serde_json::Value> {
    Json(json!({
        "status": "ok",
        "version": env!("CARGO_PKG_VERSION"),
        "peers": app.scheduler.peer_count(),
    }))
}

/// `GET /api/v1/status`: connected peers and their scores (API token required).
pub async fn status(State(app): State<SharedState>, headers: HeaderMap) -> Result<Json<serde_json::Value>, ApiError> {
    authenticate(&app, &headers)?;
    Ok(Json(json!({
        "version": env!("CARGO_PKG_VERSION"),
        "policy": {
            "enforce": app.config.models.enforce,
            "default_model": app.config.models.default,
            "allow_request_override": app.config.models.allow_request_override,
            "allowed_models": app.config.allowed_models().into_iter().map(|m| m.name).collect::<Vec<_>>(),
        },
        "peers": app.scheduler.peer_statuses(),
    })))
}

pub(crate) fn authenticate(app: &SharedState, headers: &HeaderMap) -> Result<Uuid, ApiError> {
    let token = auth::bearer(headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()))
        .ok_or_else(ApiError::unauthorized)?;
    app.db
        .use_api_token(&auth::hash_token(token))
        .map_err(ApiError::internal)?
        .ok_or_else(ApiError::unauthorized)
}

/// Releases a token's active job slot when dropped.
pub(crate) struct ActiveJobGuard {
    app: SharedState,
    token_id: Uuid,
}

impl ActiveJobGuard {
    fn acquire(app: &SharedState, token_id: Uuid) -> Result<Self, ApiError> {
        let mut active = app.active_jobs.lock().unwrap();
        let count = active.entry(token_id).or_insert(0);
        if *count >= app.config.rate_limit.max_active_jobs_per_token {
            return Err(ApiError::too_many(
                "too many jobs of this token are queued or running",
                std::time::Duration::from_secs(5),
            ));
        }
        *count += 1;
        Ok(Self {
            app: app.clone(),
            token_id,
        })
    }
}

impl Drop for ActiveJobGuard {
    fn drop(&mut self) {
        let mut active = self.app.active_jobs.lock().unwrap();
        if let Some(count) = active.get_mut(&self.token_id) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                active.remove(&self.token_id);
            }
        }
    }
}

#[derive(Default)]
struct RequestFields {
    file: Option<(Vec<u8>, Option<String>)>,
    model: Option<String>,
    language: Option<String>,
    translate: bool,
    format: Option<String>,
    stream: bool,
    split: Option<bool>,
    peer: Vec<String>,
    peer_mode: Option<String>,
    exclude_peer: Vec<String>,
}

fn split_list(value: &str) -> impl Iterator<Item = String> + '_ {
    value
        .split(',')
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(str::to_string)
}

/// Applies the peer selection policy. Returns the filter and notices for the caller.
fn resolve_peers(
    allow_peer_selection: bool,
    only: Vec<String>,
    exclude: Vec<String>,
    mode: Option<&str>,
) -> Result<(PeerFilter, Vec<String>), ApiError> {
    let mode = mode.map(str::trim).filter(|m| !m.is_empty());
    if only.is_empty() && exclude.is_empty() && mode.is_none() {
        return Ok((PeerFilter::default(), Vec::new()));
    }
    // Check the policy before validating anything: ignored fields must not cause errors.
    if !allow_peer_selection {
        let notice = "The requested peer selection was not used: this server does not allow requests to choose peers."
            .to_string();
        return Ok((PeerFilter::default(), vec![notice]));
    }
    let mut notices = Vec::new();
    let prefer = match mode {
        None => false,
        Some(_) if only.is_empty() => {
            notices.push("peer_mode was ignored because no peer was given.".to_string());
            false
        }
        Some(m) if m.eq_ignore_ascii_case("require") => false,
        Some(m) if m.eq_ignore_ascii_case("prefer") => true,
        Some(other) => {
            return Err(ApiError::bad_request(format!(
                "peer_mode must be 'require' or 'prefer', got '{other}'"
            )));
        }
    };
    Ok((PeerFilter { only, prefer, exclude }, notices))
}

pub(crate) fn parse_bool(value: &str) -> Result<bool, ApiError> {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" | "" => Ok(false),
        other => Err(ApiError::bad_request(format!("expected a boolean, got '{other}'"))),
    }
}

async fn read_fields(mut multipart: Multipart) -> Result<RequestFields, ApiError> {
    let mut fields = RequestFields::default();
    while let Some(field) = multipart
        .next_field()
        .await
        .map_err(|e| ApiError::bad_request(e.to_string()))?
    {
        let name = field.name().unwrap_or_default().to_string();
        if name == "file" {
            let file_name = field.file_name().map(str::to_string);
            let bytes = field.bytes().await.map_err(|e| ApiError::bad_request(e.to_string()))?;
            fields.file = Some((bytes.to_vec(), file_name));
            continue;
        }
        let value = field.text().await.map_err(|e| ApiError::bad_request(e.to_string()))?;
        match name.as_str() {
            "model" if !value.trim().is_empty() => fields.model = Some(value.trim().to_string()),
            "language" if !value.trim().is_empty() => fields.language = Some(value.trim().to_ascii_lowercase()),
            "translate" => fields.translate = parse_bool(&value)?,
            "format" => fields.format = Some(value),
            "stream" => fields.stream = parse_bool(&value)?,
            "split" => fields.split = Some(parse_bool(&value)?),
            "peer" => fields.peer.extend(split_list(&value)),
            "peer_mode" => fields.peer_mode = Some(value),
            // Repeatable instead of comma separated, so names with commas work.
            "exclude_peer" => {
                let value = value.trim();
                if !value.is_empty() {
                    fields.exclude_peer.push(value.to_string());
                }
            }
            _ => {}
        }
    }
    Ok(fields)
}

/// Applies the model policy. Returns the model and notices for the caller.
pub(crate) fn resolve_model(
    app: &SharedState,
    requested: Option<&str>,
) -> Result<(Option<ModelSpec>, Vec<String>, bool), ApiError> {
    let config = &app.config;
    let default = config
        .models
        .enforce
        .then(|| config.model(&config.models.default))
        .flatten();
    let Some(name) = requested else {
        return Ok((default, Vec::new(), false));
    };
    if !config.models.allow_request_override {
        let notice = format!(
            "The requested model '{name}' was not used: this server does not allow requests to override the model."
        );
        return Ok((default, vec![notice], true));
    }
    let allowed = config.allowed_models();
    match allowed.iter().find(|m| m.name == name) {
        Some(model) => Ok((Some(model.clone()), Vec::new(), false)),
        None => Err(ApiError::bad_request(format!(
            "model '{name}' is not allowed on this server; allowed models: {}",
            allowed.iter().map(|m| m.name.as_str()).collect::<Vec<_>>().join(", ")
        ))),
    }
}

pub(crate) fn validate_language(language: Option<String>) -> Result<Option<String>, ApiError> {
    match language {
        None => Ok(None),
        Some(l) if l == "auto" => Ok(None),
        Some(l) if (2..=8).contains(&l.len()) && l.chars().all(|c| c.is_ascii_alphabetic() || c == '-') => Ok(Some(l)),
        Some(l) => Err(ApiError::bad_request(format!("invalid language code '{l}'"))),
    }
}

/// Checks the API token, its rate limit and its limit of active jobs.
pub(crate) fn admit(app: &SharedState, headers: &HeaderMap) -> Result<(Uuid, ActiveJobGuard), ApiError> {
    let token_id = authorize(app, headers)?;
    let guard = ActiveJobGuard::acquire(app, token_id)?;
    Ok((token_id, guard))
}

/// Checks the API token and its rate limit.
fn authorize(app: &SharedState, headers: &HeaderMap) -> Result<Uuid, ApiError> {
    let token_id = authenticate(app, headers)?;
    if let Err(wait) = app.api_limiter.check(&token_id) {
        return Err(ApiError::too_many("rate limit exceeded", wait));
    }
    Ok(token_id)
}

/// A validated request, ready to be decoded and queued.
pub(crate) struct Submission {
    pub data: Vec<u8>,
    pub file_name: Option<String>,
    pub model: Option<ModelSpec>,
    pub language: Option<String>,
    pub translate: bool,
    /// Whether the recording may be split across peers.
    pub split: bool,
    pub peers: PeerFilter,
    pub notices: Vec<String>,
    pub override_rejected: bool,
}

/// Decodes the audio, splits long recordings and queues the job.
pub(crate) async fn submit(
    app: SharedState,
    token_id: Uuid,
    guard: ActiveJobGuard,
    started: Instant,
    created_at: i64,
    request: Submission,
) -> Result<(JobContext, JobHandle), ApiError> {
    let received = started.elapsed();
    let Submission {
        data,
        file_name,
        model,
        language,
        translate,
        split: split_allowed,
        peers,
        notices,
        override_rejected,
    } = request;
    let pcm = tokio::task::spawn_blocking(move || audio::decode(data, file_name.as_deref()))
        .await
        .map_err(ApiError::internal)?
        .map_err(|e| ApiError::bad_request(format!("{e:#}")))?;
    let decoded = started.elapsed() - received;
    let duration_ms = pcm.duration_ms();

    // Split long recordings across idle peers.
    let split = &app.config.splitting;
    let mut points = Vec::new();
    if split.enabled && split_allowed && duration_ms >= split.min_duration_secs * 1000 {
        let idle = app.scheduler.idle_peers_for(model.as_ref(), &peers);
        let by_length = (duration_ms / 1000 / split.min_part_secs) as usize;
        let parts = idle.min(split.max_parts).min(by_length);
        if parts >= 2 {
            points = audio::split_points(&pcm.samples, parts);
        }
    }

    let handle = Job::create(model.clone(), language, translate, pcm.samples, &points, peers);
    let job = handle.job.clone();
    info!(
        job = %job.id,
        token = %token_id,
        duration_s = duration_ms / 1000,
        parts = job.parts.len(),
        model = model.as_ref().map_or("peer default", |m| m.name.as_str()),
        "job queued"
    );
    app.scheduler.submit(job);

    let context = JobContext {
        app,
        token_id,
        created_at,
        started,
        received,
        decoded,
        notices,
        override_rejected,
        guard,
    };
    Ok((context, handle))
}

/// `POST /api/v1/transcriptions`
pub async fn transcribe(
    State(app): State<SharedState>,
    headers: HeaderMap,
    multipart: Multipart,
) -> Result<Response, ApiError> {
    let started = Instant::now();
    let created_at = crate::db::now();
    let key = kept::job_id(&headers)?;
    // A kept job takes its slot only once it is known to be new: a retried upload must
    // not be refused for the slot its own first attempt holds.
    let (token_id, guard) = match key {
        None => admit(&app, &headers).map(|(token_id, guard)| (token_id, Some(guard)))?,
        Some(_) => (authorize(&app, &headers)?, None),
    };

    let mut fields = read_fields(multipart).await?;
    let (peers, peer_notices) = resolve_peers(
        app.config.api.allow_peer_selection,
        std::mem::take(&mut fields.peer),
        std::mem::take(&mut fields.exclude_peer),
        fields.peer_mode.as_deref(),
    )?;
    let (data, file_name) = fields
        .file
        .ok_or_else(|| ApiError::bad_request("the 'file' field is required"))?;
    let format = match fields.format.as_deref() {
        None => OutputFormat::Json,
        Some(f) => {
            OutputFormat::parse(f).ok_or_else(|| ApiError::bad_request("format must be json, text, srt or vtt"))?
        }
    };
    let language = validate_language(fields.language)?;
    let (model, mut notices, override_rejected) = resolve_model(&app, fields.model.as_deref())?;
    notices.extend(peer_notices);

    if let Some(key) = key
        && let Some(existing) = app.kept.find_own(token_id, key)?
    {
        return Ok(kept_answer(existing, fields.stream));
    }
    let guard = match guard {
        Some(guard) => guard,
        None => ActiveJobGuard::acquire(&app, token_id)?,
    };
    let kept_job = match key {
        None => None,
        Some(key) => match app.kept.register(token_id, key)? {
            (job, true) => Some(job),
            // Another upload with this id got there first.
            (job, false) => return Ok(kept_answer(job, fields.stream)),
        },
    };

    let submission = Submission {
        data,
        file_name,
        model,
        language,
        translate: fields.translate,
        split: fields.split != Some(false),
        peers,
        notices,
        override_rejected,
    };
    let submitted = submit(app, token_id, guard, started, created_at, submission).await;
    let (context, handle) = match (submitted, kept_job) {
        (Ok(submitted), None) => submitted,
        (Ok((context, handle)), Some(job)) => {
            if job.has_ended() {
                // Stopped while its audio was being decoded.
                handle.job.fail(kept::STOPPED.to_string());
            }
            keep(context, handle, job.clone());
            return Ok(kept_answer(job, fields.stream));
        }
        (Err(e), job) => {
            // A retry of an unreadable file gets the same answer.
            if let Some(job) = job {
                job.end(Err(e.message.clone()));
            }
            return Err(e);
        }
    };
    if fields.stream {
        Ok(stream_response(context, handle).into_response())
    } else {
        wait_response(context, handle, format).await
    }
}

/// Bounds of the `seconds` parameter of a warm-up.
const WARM_UP_DEFAULT_SECS: u64 = 30;
const WARM_UP_MAX_SECS: u64 = 120;

#[derive(Deserialize)]
pub struct WarmUpQuery {
    model: Option<String>,
    seconds: Option<u64>,
}

/// `POST /api/v1/warmup`: the caller is about to send a short recording. Wakes the GPU of
/// the peer that would get it now, so that it does not have to wait for that.
pub async fn warm_up(
    State(app): State<SharedState>,
    headers: HeaderMap,
    Query(query): Query<WarmUpQuery>,
) -> Result<Response, ApiError> {
    let token_id = authenticate(&app, &headers)?;
    if let Err(wait) = app.warm_up_limiter.check(&token_id) {
        return Err(ApiError::too_many("rate limit exceeded", wait));
    }
    let name = query.model.as_deref().map(str::trim).filter(|m| !m.is_empty());
    let (model, _, _) = resolve_model(&app, name)?;
    let seconds = query.seconds.unwrap_or(WARM_UP_DEFAULT_SECS).clamp(1, WARM_UP_MAX_SECS);
    let warming = app.scheduler.warm_up(model.as_ref(), Duration::from_secs(seconds));
    Ok((StatusCode::ACCEPTED, Json(json!({ "warming": warming }))).into_response())
}

pub(crate) struct JobContext {
    app: SharedState,
    token_id: Uuid,
    created_at: i64,
    started: Instant,
    /// How long the upload took, from the request's headers on.
    received: Duration,
    /// How long decoding the audio took.
    decoded: Duration,
    notices: Vec<String>,
    override_rejected: bool,
    guard: ActiveJobGuard,
}

impl JobContext {
    pub(crate) fn notices(&self) -> &[String] {
        &self.notices
    }

    pub(crate) fn finish(&self, job: &Arc<Job>, outcome: &Result<FinalTranscript, String>) {
        let total_ms = self.started.elapsed().as_millis() as u64;
        let record = JobRecord {
            id: job.id,
            api_token_id: self.token_id,
            created_at: self.created_at,
            status: if outcome.is_ok() { "done" } else { "failed" },
            model: job.model.as_ref().map(|m| m.name.clone()),
            language: outcome.as_ref().ok().map(|t| t.language.clone()),
            audio_ms: job.audio_ms,
            words: outcome.as_ref().ok().map(|t| t.words as u64),
            parts: job.parts.len(),
            queue_ms: job.queue_time().map(|d| d.as_millis() as u64),
            total_ms,
            override_rejected: self.override_rejected,
            error: outcome.as_ref().err().cloned(),
        };
        match outcome {
            Ok(t) => info!(job = %job.id, words = t.words, total_ms, language = %t.language, "job finished"),
            Err(e) => warn!(job = %job.id, error = %e, "job failed"),
        }
        // The answer does not wait for the disk.
        let db = self.app.db.clone();
        tokio::task::spawn_blocking(move || {
            if let Err(e) = db.record_job(&record) {
                warn!("storing job statistics failed: {e:#}");
            }
        });
    }
}

pub(crate) fn assemble(job: &Job, results: Vec<TranscriptResult>, notices: Vec<String>) -> FinalTranscript {
    // The language most parts agree on.
    let mut languages: Vec<&str> = results
        .iter()
        .map(|r| r.language.as_str())
        .filter(|l| !l.is_empty())
        .collect();
    languages.sort_unstable();
    let language = languages
        .chunk_by(|a, b| a == b)
        .max_by_key(|group| group.len())
        .and_then(|group| group.first())
        .map_or_else(String::new, |l| (*l).to_string());
    let segments = results.into_iter().flat_map(|r| r.segments).collect();
    FinalTranscript::new(
        job.id,
        segments,
        language,
        job.model.as_ref().map(|m| m.name.clone()),
        job.audio_ms,
        job.parts.len(),
        notices,
    )
}

/// Waits for the job, records its statistics and releases the token's job slot.
/// Also returns the `Server-Timing` header's value.
pub(crate) async fn wait_for(context: JobContext, handle: JobHandle) -> Result<(FinalTranscript, HeaderValue), String> {
    let JobHandle { job, outcome, .. } = handle;
    // If the caller disconnects, this future is dropped and the job is cancelled.
    let cancel_on_drop = job.cancel.clone().drop_guard();
    let outcome = outcome
        .await
        .unwrap_or_else(|_| Err("the job was cancelled".to_string()));
    cancel_on_drop.disarm();
    let transcript = outcome.map(|results| assemble(&job, results, context.notices.clone()));
    context.finish(&job, &transcript);
    let timing = server_timing(
        context.received,
        context.decoded,
        job.timings(),
        context.started.elapsed(),
    );
    transcript.map(|t| (t, timing))
}

/// Where the time of a request went, in milliseconds, for the `Server-Timing` header.
fn server_timing(upload: Duration, decode: Duration, job: Timings, total: Duration) -> HeaderValue {
    let entries = [
        ("upload", upload),
        ("decode", decode),
        ("queue", job.queue),
        ("network", job.network),
        ("peer", job.peer),
        ("engine", job.engine),
        ("total", total),
    ];
    let text: Vec<String> = entries
        .iter()
        .map(|(name, time)| format!("{name};dur={:.1}", time.as_secs_f64() * 1000.0))
        .collect();
    HeaderValue::from_str(&text.join(", ")).expect("names and numbers are valid in a header")
}

/// Adds one `X-VerbaRelay-Notice` header per notice.
pub(crate) fn notice_headers(response: &mut Response, notices: &[String]) {
    for notice in notices {
        if let Ok(value) = HeaderValue::from_str(notice) {
            response.headers_mut().append("x-verbarelay-notice", value);
        }
    }
}

async fn wait_response(context: JobContext, handle: JobHandle, format: OutputFormat) -> Result<Response, ApiError> {
    let (transcript, timing) = wait_for(context, handle)
        .await
        .map_err(|e| ApiError::new(axum::http::StatusCode::BAD_GATEWAY, e))?;
    let mut response = (
        [(header::CONTENT_TYPE, format.content_type())],
        transcript.render(format),
    )
        .into_response();
    response.headers_mut().insert(SERVER_TIMING, timing);
    if format != OutputFormat::Json {
        notice_headers(&mut response, &transcript.notices);
    }
    Ok(response)
}

fn sse_event(name: &str, data: Value) -> Event {
    Event::default().event(name).data(data.to_string())
}

/// The `queued` event's data.
fn queued_data(job: &Job, notices: &[String]) -> Value {
    json!({
        "job_id": job.id,
        "duration_ms": job.audio_ms,
        "parts": job.parts.len(),
        "notices": notices,
    })
}

/// An `assigned` or `segment` event's name and data.
fn job_event(event: JobEvent) -> (&'static str, Value) {
    match event {
        JobEvent::Assigned { part, peer } => ("assigned", json!({ "part": part, "peer": peer })),
        JobEvent::Segment { part, segment } => (
            "segment",
            json!({ "part": part, "start_ms": segment.start_ms, "end_ms": segment.end_ms, "text": segment.text }),
        ),
    }
}

/// Runs a kept job to the end, whoever is listening, and records what it reports.
fn keep(context: JobContext, handle: JobHandle, kept: Arc<KeptJob>) {
    tokio::spawn(async move {
        let JobHandle {
            job,
            mut events,
            mut outcome,
        } = handle;
        kept.set_job(job.clone());
        kept.push("queued", queued_data(&job, &context.notices));
        for notice in &context.notices {
            kept.push("notice", json!({ "message": notice }));
        }
        let result = loop {
            tokio::select! {
                Some(event) = events.recv() => {
                    let (name, data) = job_event(event);
                    kept.push(name, data);
                }
                result = &mut outcome => break result.unwrap_or_else(|_| Err("the job was cancelled".to_string())),
            }
        };
        while let Ok(event) = events.try_recv() {
            let (name, data) = job_event(event);
            kept.push(name, data);
        }
        let transcript = result.map(|results| assemble(&job, results, context.notices.clone()));
        context.finish(&job, &transcript);
        info!(job = %job.id, kept = %kept.id, "kept job ended");
        kept.end(transcript);
        drop(context.guard);
    });
}

/// The answer to an upload of a kept job: its event stream with `stream=true`, else its
/// state right away (202).
fn kept_answer(job: Arc<KeptJob>, stream: bool) -> Response {
    if stream {
        let (tx, rx) = mpsc::channel::<Event>(64);
        tokio::spawn(follow(job, tx));
        Sse::new(ReceiverStream::new(rx).map(Ok::<_, Infallible>))
            .keep_alive(KeepAlive::default())
            .into_response()
    } else {
        (StatusCode::ACCEPTED, Json(job.summary())).into_response()
    }
}

/// Sends a kept job's events from the first, then live, until it ends or the caller goes.
async fn follow(job: Arc<KeptJob>, tx: mpsc::Sender<Event>) {
    // Subscribed before reading, so an event added in between still wakes this up.
    let mut changes = job.subscribe();
    let mut next = 0;
    loop {
        let (events, ended) = job.events_from(next);
        next += events.len();
        for (name, data) in events {
            if tx.send(sse_event(name, data)).await.is_err() {
                return;
            }
        }
        if ended {
            return;
        }
        tokio::select! {
            changed = changes.changed() => if changed.is_err() { return },
            () = tx.closed() => return,
        }
    }
}

const NO_SUCH_JOB: &str = "there is no job with this id";

#[derive(Deserialize)]
pub struct JobQuery {
    wait: Option<String>,
}

/// `GET /api/v1/transcriptions/{id}`: a kept job's state and, once done, its transcript.
/// With `wait=true` the answer comes when the job has ended (or after an hour without
/// the upload arriving: `"status": "unknown"`), preceded by a space every 15 seconds.
pub async fn job(
    State(app): State<SharedState>,
    headers: HeaderMap,
    Path(id): Path<Uuid>,
    Query(query): Query<JobQuery>,
) -> Result<Response, ApiError> {
    let token_id = authorize(&app, &headers)?;
    let wait = query.wait.as_deref().map(parse_bool).transpose()?.unwrap_or(false);
    if !wait {
        let job = app
            .kept
            .find(token_id, id)
            .ok_or_else(|| ApiError::new(StatusCode::NOT_FOUND, NO_SUCH_JOB))?;
        return Ok(Json(job.summary()).into_response());
    }
    let (tx, rx) = mpsc::channel::<Result<Bytes, Infallible>>(4);
    tokio::spawn(async move {
        let ended = async {
            let job = app
                .kept
                .wait_for(token_id, id, Instant::now() + kept::ARRIVAL_WAIT)
                .await?;
            job.ended().await;
            Some(job)
        };
        tokio::pin!(ended);
        // JSON allows white space before the value; it keeps the connection busy.
        let mut keep_alive = tokio::time::interval(std::time::Duration::from_secs(15));
        let answer = loop {
            tokio::select! {
                job = &mut ended => break job.map_or_else(|| json!({ "id": id, "status": "unknown" }), |j| j.summary()),
                _ = keep_alive.tick() => if tx.send(Ok(Bytes::from_static(b" "))).await.is_err() { return },
            }
        };
        let _ = tx.send(Ok(Bytes::from(format!("{answer}\n")))).await;
    });
    Ok((
        [(header::CONTENT_TYPE, "application/json")],
        Body::from_stream(ReceiverStream::new(rx)),
    )
        .into_response())
}

/// `DELETE /api/v1/transcriptions/{id}`: stops a kept job. 204 when it was stopped, 200
/// with its state when it had already ended.
pub async fn stop_job(
    State(app): State<SharedState>,
    headers: HeaderMap,
    Path(id): Path<Uuid>,
) -> Result<Response, ApiError> {
    let token_id = authorize(&app, &headers)?;
    let job = app
        .kept
        .find(token_id, id)
        .ok_or_else(|| ApiError::new(StatusCode::NOT_FOUND, NO_SUCH_JOB))?;
    if job.stop() {
        info!(kept = %id, "kept job stopped by its caller");
        Ok(StatusCode::NO_CONTENT.into_response())
    } else {
        Ok(Json(job.summary()).into_response())
    }
}

/// `GET /api/v1/transcriptions/{id}/events`: a kept job's event stream from the start,
/// then live. Waits for the upload to arrive, at most an hour.
pub async fn job_events(
    State(app): State<SharedState>,
    headers: HeaderMap,
    Path(id): Path<Uuid>,
) -> Result<Response, ApiError> {
    let token_id = authorize(&app, &headers)?;
    let (tx, rx) = mpsc::channel::<Event>(64);
    tokio::spawn(async move {
        let job = tokio::select! {
            job = app.kept.wait_for(token_id, id, Instant::now() + kept::ARRIVAL_WAIT) => job,
            () = tx.closed() => return,
        };
        match job {
            Some(job) => follow(job, tx).await,
            None => {
                let _ = tx.send(sse_event("error", json!({ "error": NO_SUCH_JOB }))).await;
            }
        }
    });
    Ok(Sse::new(ReceiverStream::new(rx).map(Ok::<_, Infallible>))
        .keep_alive(KeepAlive::default())
        .into_response())
}

fn stream_response(
    context: JobContext,
    handle: JobHandle,
) -> Sse<impl tokio_stream::Stream<Item = Result<Event, Infallible>>> {
    let (tx, rx) = mpsc::channel::<Event>(64);
    let JobHandle {
        job,
        mut events,
        mut outcome,
    } = handle;

    tokio::spawn(async move {
        let send = |event: Event| {
            let tx = tx.clone();
            async move { tx.send(event).await.is_ok() }
        };
        let mut alive = send(sse_event("queued", queued_data(&job, &context.notices))).await;
        for notice in &context.notices {
            alive &= send(sse_event("notice", json!({ "message": notice }))).await;
        }

        let forward = |event: JobEvent| {
            let (name, data) = job_event(event);
            sse_event(name, data)
        };

        let result = loop {
            if !alive {
                break Err("the client disconnected".to_string());
            }
            tokio::select! {
                Some(event) = events.recv() => alive = send(forward(event)).await,
                result = &mut outcome => break result.unwrap_or_else(|_| Err("the job was cancelled".to_string())),
                () = tx.closed() => alive = false,
            }
        };
        if !alive {
            job.cancel.cancel();
        }
        // Segments that arrived together with the final result.
        while let Ok(event) = events.try_recv() {
            send(forward(event)).await;
        }

        let transcript = result.map(|results| assemble(&job, results, context.notices.clone()));
        context.finish(&job, &transcript);
        match &transcript {
            Ok(t) => send(sse_event("done", serde_json::to_value(t).unwrap_or_default())).await,
            Err(e) => send(sse_event("error", json!({ "error": e }))).await,
        };
        drop(context.guard);
    });

    Sse::new(ReceiverStream::new(rx).map(Ok)).keep_alive(KeepAlive::default())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::to_bytes;

    use crate::app::AppState;
    use crate::config::ServerConfig;
    use crate::db::Db;
    use crate::formats::FinalTranscript;
    use crate::scheduler::Scheduler;

    /// App state with one API token; returns the headers that use it and its id.
    fn state_with_token(name: &str) -> (SharedState, HeaderMap, Uuid) {
        let config: ServerConfig = toml::from_str(crate::config::EXAMPLE_CONFIG).unwrap();
        let config = Arc::new(config);
        let db = Arc::new(Db::open_in_memory().unwrap());
        let scheduler = Scheduler::new(config.clone(), db.clone());
        let state = AppState::new(config, db, scheduler);
        let (headers, id) = add_token(&state, name);
        (state, headers, id)
    }

    fn add_token(state: &SharedState, name: &str) -> (HeaderMap, Uuid) {
        let token = format!("vr_test_{name}");
        let id = Uuid::new_v4();
        state
            .db
            .insert_api_token(id, name, &auth::hash_token(&token), None)
            .unwrap();
        let mut headers = HeaderMap::new();
        headers.insert(header::AUTHORIZATION, format!("Bearer {token}").parse().unwrap());
        (headers, id)
    }

    fn query(wait: Option<&str>) -> Query<JobQuery> {
        Query(JobQuery {
            wait: wait.map(str::to_string),
        })
    }

    fn transcript() -> FinalTranscript {
        let segment = verbarelay_protocol::transcript::Segment {
            start_ms: 0,
            end_ms: 900,
            text: " Hallo.".into(),
        };
        FinalTranscript::new(Uuid::nil(), vec![segment], "de".into(), None, 1000, 1, vec![])
    }

    async fn text(response: Response) -> String {
        String::from_utf8(to_bytes(response.into_body(), usize::MAX).await.unwrap().to_vec()).unwrap()
    }

    #[test]
    fn server_timing_lists_every_stage() {
        let job = Timings {
            queue: Duration::from_micros(150),
            network: Duration::from_millis(9),
            peer: Duration::from_millis(1),
            engine: Duration::from_millis(80),
        };
        let header = server_timing(
            Duration::from_micros(400),
            Duration::from_micros(700),
            job,
            Duration::from_micros(92_300),
        );
        assert_eq!(
            header.to_str().unwrap(),
            "upload;dur=0.4, decode;dur=0.7, queue;dur=0.1, network;dur=9.0, peer;dur=1.0, engine;dur=80.0, total;dur=92.3"
        );
    }

    #[tokio::test]
    async fn announcing_a_job_needs_a_token_and_does_not_use_up_requests() {
        let (state, headers, id) = state_with_token("phone");
        let warm = |headers: HeaderMap, model: Option<&str>| {
            let query = Query(WarmUpQuery {
                model: model.map(str::to_string),
                seconds: None,
            });
            warm_up(State(state.clone()), headers, query)
        };
        let status = |result: Result<Response, ApiError>| result.map_or_else(|e| e.status, |r| r.status());
        assert_eq!(status(warm(HeaderMap::new(), None).await), StatusCode::UNAUTHORIZED);
        assert_eq!(
            status(warm(headers.clone(), Some("nope")).await),
            StatusCode::BAD_REQUEST
        );

        let answer = warm(headers.clone(), Some("large-v3-turbo")).await.unwrap();
        assert_eq!(answer.status(), StatusCode::ACCEPTED);
        assert_eq!(text(answer).await, r#"{"warming":false}"#, "no peer is connected");

        let burst = state.config.rate_limit.burst;
        for _ in 0..burst {
            let _ = warm(headers.clone(), None).await;
        }
        assert_eq!(status(warm(headers, None).await), StatusCode::TOO_MANY_REQUESTS);
        assert!(state.api_limiter.check(&id).is_ok());
    }

    #[tokio::test]
    async fn a_kept_job_is_found_only_with_its_own_token() {
        let (app, headers, token_id) = state_with_token("phone");
        let (other_headers, _) = add_token(&app, "laptop");
        let id = Uuid::new_v4();
        let unknown = job(State(app.clone()), headers.clone(), Path(id), query(None)).await;
        assert_eq!(unknown.unwrap_err().status, StatusCode::NOT_FOUND);

        let (kept, _) = app.kept.register(token_id, id).unwrap();
        kept.push("queued", json!({}));
        let response = job(State(app.clone()), headers.clone(), Path(id), query(None))
            .await
            .unwrap();
        let summary: Value = serde_json::from_str(&text(response).await).unwrap();
        assert_eq!(summary["status"], "queued");

        let theirs = job(State(app.clone()), other_headers, Path(id), query(Some("no"))).await;
        assert_eq!(theirs.unwrap_err().status, StatusCode::NOT_FOUND);
        let bad = job(State(app), headers, Path(id), query(Some("maybe"))).await;
        assert_eq!(bad.unwrap_err().status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn waiting_covers_an_upload_still_on_its_way() {
        let (app, headers, token_id) = state_with_token("phone");
        let id = Uuid::new_v4();
        // The result is asked for before the upload has arrived, as a phone does when it
        // hands both to its background transfer service at once.
        let response = job(State(app.clone()), headers, Path(id), query(Some("true")))
            .await
            .unwrap();
        assert_eq!(response.headers()[header::CONTENT_TYPE], "application/json");
        let body = tokio::spawn(text(response));
        tokio::time::sleep(Duration::from_millis(50)).await;
        let (kept, _) = app.kept.register(token_id, id).unwrap();
        kept.push("assigned", json!({ "part": 0, "peer": "desk" }));
        kept.end(Ok(transcript()));
        let body = tokio::time::timeout(Duration::from_secs(5), body)
            .await
            .unwrap()
            .unwrap();
        // Spaces first (one right away), then the answer.
        assert!(body.starts_with(' '), "{body:?}");
        let summary: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(summary["status"], "done");
        assert_eq!(summary["transcript"]["text"], "Hallo.");
    }

    #[tokio::test]
    async fn the_event_stream_starts_from_the_beginning() {
        let (app, headers, token_id) = state_with_token("phone");
        let id = Uuid::new_v4();
        let (kept, _) = app.kept.register(token_id, id).unwrap();
        kept.push("queued", json!({ "duration_ms": 1000, "parts": 1, "notices": [] }));
        kept.push("assigned", json!({ "part": 0, "peer": "desk" }));
        let response = job_events(State(app), headers, Path(id)).await.unwrap();
        let body = tokio::spawn(text(response));
        tokio::time::sleep(Duration::from_millis(50)).await;
        kept.end(Ok(transcript()));
        let body = tokio::time::timeout(Duration::from_secs(5), body)
            .await
            .unwrap()
            .unwrap();
        let names: Vec<&str> = body.lines().filter_map(|l| l.strip_prefix("event: ")).collect();
        assert_eq!(names, ["queued", "assigned", "done"]);
    }

    #[tokio::test]
    async fn a_kept_job_runs_without_a_listener_and_frees_its_slot() {
        let (app, _, token_id) = state_with_token("phone");
        let (kept, _) = app.kept.register(token_id, Uuid::new_v4()).unwrap();
        let guard = ActiveJobGuard::acquire(&app, token_id).unwrap();
        let context = JobContext {
            app: app.clone(),
            token_id,
            created_at: crate::db::now(),
            started: Instant::now(),
            received: Duration::ZERO,
            decoded: Duration::ZERO,
            notices: vec!["a notice".into()],
            override_rejected: false,
            guard,
        };
        let handle = Job::create(None, None, false, vec![0; 16_000], &[], PeerFilter::default());
        let job = handle.job.clone();
        keep(context, handle, kept.clone());
        tokio::time::sleep(Duration::from_millis(50)).await;
        // Nobody follows it, and still nothing cancels it.
        assert!(!job.cancel.is_cancelled());
        assert_eq!(kept.status(), kept::Status::Queued);
        job.fail("no peer could finish the job".into());
        tokio::time::timeout(Duration::from_secs(5), kept.ended())
            .await
            .unwrap();
        assert_eq!(kept.summary()["error"], "no peer could finish the job");
        let names: Vec<_> = kept.events_from(0).0.iter().map(|(n, _)| *n).collect();
        assert_eq!(names, ["queued", "notice", "error"]);
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(app.active_jobs.lock().unwrap().get(&token_id).is_none());
    }

    #[tokio::test]
    async fn delete_stops_a_kept_job() {
        let (app, headers, token_id) = state_with_token("phone");
        let id = Uuid::new_v4();
        let (kept, _) = app.kept.register(token_id, id).unwrap();
        let guard = ActiveJobGuard::acquire(&app, token_id).unwrap();
        let context = JobContext {
            app: app.clone(),
            token_id,
            created_at: crate::db::now(),
            started: Instant::now(),
            received: Duration::ZERO,
            decoded: Duration::ZERO,
            notices: vec![],
            override_rejected: false,
            guard,
        };
        let handle = Job::create(None, None, false, vec![0; 16_000], &[], PeerFilter::default());
        let job = handle.job.clone();
        keep(context, handle, kept.clone());
        tokio::time::sleep(Duration::from_millis(50)).await;

        let response = stop_job(State(app.clone()), headers.clone(), Path(id)).await.unwrap();
        assert_eq!(response.status(), StatusCode::NO_CONTENT);
        assert!(job.cancel.is_cancelled());
        tokio::time::timeout(Duration::from_secs(5), kept.ended())
            .await
            .unwrap();
        let again = stop_job(State(app.clone()), headers, Path(id)).await.unwrap();
        assert_eq!(again.status(), StatusCode::OK);
        assert_eq!(kept.status(), kept::Status::Failed);
        assert_eq!(kept.summary()["error"], kept::STOPPED);
        // The audio is not kept for the hour after the end.
        assert_eq!(Arc::strong_count(&job), 1);
    }

    #[test]
    fn a_job_stopped_before_it_was_queued_ends_at_once() {
        let (app, _, token_id) = state_with_token("phone");
        let (kept, _) = app.kept.register(token_id, Uuid::new_v4()).unwrap();
        assert!(kept.stop());
        assert!(kept.has_ended());
        assert!(!kept.stop());
    }

    #[tokio::test]
    async fn an_upload_answers_from_the_kept_job() {
        let (app, _, token_id) = state_with_token("phone");
        let (kept, _) = app.kept.register(token_id, Uuid::new_v4()).unwrap();
        let response = kept_answer(kept.clone(), false);
        assert_eq!(response.status(), StatusCode::ACCEPTED);
        let summary: Value = serde_json::from_str(&text(response).await).unwrap();
        assert_eq!(summary["id"], kept.id.to_string());
        assert_eq!(summary["status"], "queued");
    }

    fn names(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn peer_fields_are_ignored_without_errors_when_selection_is_off() {
        let (filter, notices) = resolve_peers(false, names(&["a"]), vec![], Some("preferred")).unwrap();
        assert!(filter.is_empty());
        assert_eq!(notices.len(), 1);
        let (filter, notices) = resolve_peers(false, vec![], vec![], Some("prefer")).unwrap();
        assert!(filter.is_empty());
        assert_eq!(notices.len(), 1);
        let (_, notices) = resolve_peers(false, vec![], vec![], None).unwrap();
        assert!(notices.is_empty());
    }

    #[test]
    fn peer_mode_is_validated_and_needs_a_peer() {
        assert!(resolve_peers(true, names(&["a"]), vec![], Some("preferred")).is_err());
        let (filter, notices) = resolve_peers(true, names(&["a"]), vec![], Some(" Prefer ")).unwrap();
        assert!(filter.prefer && notices.is_empty());
        let (filter, notices) = resolve_peers(true, vec![], names(&["b"]), Some("prefer")).unwrap();
        assert!(!filter.prefer);
        assert!(notices[0].contains("peer_mode was ignored"), "{notices:?}");
    }
}
