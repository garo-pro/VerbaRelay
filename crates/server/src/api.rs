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
//! The OpenAI-compatible endpoints in [`crate::openai`] reuse everything here.

use std::convert::Infallible;
use std::sync::Arc;
use std::time::Instant;

use axum::Json;
use axum::extract::{Multipart, State};
use axum::http::{HeaderMap, HeaderValue, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde_json::json;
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
use crate::scheduler::{Job, JobEvent, JobHandle, PeerFilter};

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
struct ActiveJobGuard {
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
pub(crate) struct RequestFields {
    pub file: Option<(Vec<u8>, Option<String>)>,
    pub model: Option<String>,
    pub language: Option<String>,
    pub translate: bool,
    pub format: Option<String>,
    /// The OpenAI name of `format`, read only by the OpenAI-compatible endpoints.
    pub response_format: Option<String>,
    pub stream: bool,
    pub split: Option<bool>,
    pub peer: Vec<String>,
    pub peer_mode: Option<String>,
    pub exclude_peer: Vec<String>,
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

fn parse_bool(value: &str) -> Result<bool, ApiError> {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" | "" => Ok(false),
        other => Err(ApiError::bad_request(format!("expected a boolean, got '{other}'"))),
    }
}

pub(crate) async fn read_fields(mut multipart: Multipart) -> Result<RequestFields, ApiError> {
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
            "response_format" => fields.response_format = Some(value),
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
fn resolve_model(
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

fn validate_language(language: Option<String>) -> Result<Option<String>, ApiError> {
    match language {
        None => Ok(None),
        Some(l) if l == "auto" => Ok(None),
        Some(l) if (2..=8).contains(&l.len()) && l.chars().all(|c| c.is_ascii_alphabetic() || c == '-') => Ok(Some(l)),
        Some(l) => Err(ApiError::bad_request(format!("invalid language code '{l}'"))),
    }
}

/// A request that passed authentication, the rate limit and the active job limit.
pub(crate) struct Admission {
    token_id: Uuid,
    guard: ActiveJobGuard,
    started: Instant,
    created_at: i64,
}

/// Authenticates the caller and reserves one of its job slots.
pub(crate) fn admit(app: &SharedState, headers: &HeaderMap) -> Result<Admission, ApiError> {
    let started = Instant::now();
    let created_at = crate::db::now();
    let token_id = authenticate(app, headers)?;
    if let Err(wait) = app.api_limiter.check(&token_id) {
        return Err(ApiError::too_many("rate limit exceeded", wait));
    }
    let guard = ActiveJobGuard::acquire(app, token_id)?;
    Ok(Admission {
        token_id,
        guard,
        started,
        created_at,
    })
}

/// `POST /api/v1/transcriptions`
pub async fn transcribe(
    State(app): State<SharedState>,
    headers: HeaderMap,
    multipart: Multipart,
) -> Result<Response, ApiError> {
    let admission = admit(&app, &headers)?;
    let fields = read_fields(multipart).await?;
    let format = match fields.format.as_deref() {
        None => OutputFormat::Json,
        Some(f) => {
            OutputFormat::parse(f).ok_or_else(|| ApiError::bad_request("format must be json, text, srt or vtt"))?
        }
    };
    let stream = fields.stream;
    let (context, handle) = start_job(app, admission, fields).await?;
    if stream {
        return Ok(stream_response(context, handle, Dialect::Native).into_response());
    }
    let transcript = wait_for(context, handle).await?;
    let mut response = (
        [(header::CONTENT_TYPE, format.content_type())],
        transcript.render(format),
    )
        .into_response();
    if format != OutputFormat::Json {
        add_notice_headers(&mut response, &transcript.notices);
    }
    Ok(response)
}

/// Validates the request, decodes the audio and queues the job.
pub(crate) async fn start_job(
    app: SharedState,
    admission: Admission,
    mut fields: RequestFields,
) -> Result<(JobContext, JobHandle), ApiError> {
    let (peers, peer_notices) = resolve_peers(
        app.config.api.allow_peer_selection,
        std::mem::take(&mut fields.peer),
        std::mem::take(&mut fields.exclude_peer),
        fields.peer_mode.as_deref(),
    )?;
    let (data, file_name) = fields
        .file
        .ok_or_else(|| ApiError::bad_request("the 'file' field is required"))?;
    let language = validate_language(fields.language)?;
    let (model, mut notices, override_rejected) = resolve_model(&app, fields.model.as_deref())?;
    notices.extend(peer_notices);

    let pcm = tokio::task::spawn_blocking(move || audio::decode(data, file_name.as_deref()))
        .await
        .map_err(ApiError::internal)?
        .map_err(|e| ApiError::bad_request(format!("{e:#}")))?;
    let duration_ms = pcm.duration_ms();

    // Split long recordings across idle peers.
    let split = &app.config.splitting;
    let mut points = Vec::new();
    if split.enabled && fields.split != Some(false) && duration_ms >= split.min_duration_secs * 1000 {
        let idle = app.scheduler.idle_peers_for(model.as_ref(), &peers);
        let by_length = (duration_ms / 1000 / split.min_part_secs) as usize;
        let parts = idle.min(split.max_parts).min(by_length);
        if parts >= 2 {
            points = audio::split_points(&pcm.samples, parts);
        }
    }

    let handle = Job::create(model.clone(), language, fields.translate, pcm.samples, &points, peers);
    let job = handle.job.clone();
    info!(
        job = %job.id,
        token = %admission.token_id,
        duration_s = duration_ms / 1000,
        parts = job.parts.len(),
        model = model.as_ref().map_or("peer default", |m| m.name.as_str()),
        "job queued"
    );
    app.scheduler.submit(job.clone());

    let context = JobContext {
        app,
        token_id: admission.token_id,
        created_at: admission.created_at,
        started: admission.started,
        notices,
        override_rejected,
        guard: admission.guard,
    };
    Ok((context, handle))
}

/// Adds notices as `X-VerbaRelay-Notice` headers, for formats that have no place for them.
pub(crate) fn add_notice_headers(response: &mut Response, notices: &[String]) {
    for notice in notices {
        if let Ok(value) = HeaderValue::from_str(notice) {
            response.headers_mut().append("x-verbarelay-notice", value);
        }
    }
}

pub(crate) struct JobContext {
    app: SharedState,
    token_id: Uuid,
    created_at: i64,
    started: Instant,
    /// Shown to the caller; endpoints may add their own before waiting.
    pub notices: Vec<String>,
    override_rejected: bool,
    guard: ActiveJobGuard,
}

impl JobContext {
    fn finish(&self, job: &Arc<Job>, outcome: &Result<FinalTranscript, String>) {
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
        if let Err(e) = self.app.db.record_job(&record) {
            warn!("storing job statistics failed: {e:#}");
        }
    }
}

fn assemble(job: &Job, results: Vec<TranscriptResult>, notices: Vec<String>) -> FinalTranscript {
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

/// Waits for the job and records it. Cancels the job if the caller goes away.
pub(crate) async fn wait_for(context: JobContext, handle: JobHandle) -> Result<FinalTranscript, ApiError> {
    let JobHandle { job, outcome, .. } = handle;
    // If the caller disconnects, this future is dropped and the job is cancelled.
    let cancel_on_drop = job.cancel.clone().drop_guard();
    let outcome = outcome
        .await
        .unwrap_or_else(|_| Err("the job was cancelled".to_string()));
    cancel_on_drop.disarm();
    let transcript = outcome.map(|results| assemble(&job, results, context.notices.clone()));
    context.finish(&job, &transcript);
    drop(context.guard);
    transcript.map_err(|e| ApiError::new(axum::http::StatusCode::BAD_GATEWAY, e))
}

/// The event format of a streamed response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Dialect {
    /// Named events: queued, notice, assigned, segment, done, error.
    Native,
    /// OpenAI's `transcript.text.delta` and `transcript.text.done`.
    OpenAi,
}

fn sse_event(name: &str, data: serde_json::Value) -> Event {
    Event::default().event(name).data(data.to_string())
}

pub(crate) fn stream_response(
    context: JobContext,
    handle: JobHandle,
    dialect: Dialect,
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
        let mut alive = true;
        if dialect == Dialect::Native {
            let queued = json!({
                "job_id": job.id,
                "duration_ms": job.audio_ms,
                "parts": job.parts.len(),
                "notices": context.notices,
            });
            alive = send(sse_event("queued", queued)).await;
            for notice in &context.notices {
                alive &= send(sse_event("notice", json!({ "message": notice }))).await;
            }
        }

        let mut deltas = crate::openai::Deltas::default();
        let mut forward = |event: JobEvent| match (dialect, event) {
            (Dialect::Native, JobEvent::Assigned { part, peer }) => {
                Some(sse_event("assigned", json!({ "part": part, "peer": peer })))
            }
            (Dialect::Native, JobEvent::Segment { part, segment }) => Some(sse_event(
                "segment",
                json!({ "part": part, "start_ms": segment.start_ms, "end_ms": segment.end_ms, "text": segment.text }),
            )),
            (Dialect::OpenAi, JobEvent::Segment { segment, .. }) => deltas.event(&segment),
            (Dialect::OpenAi, JobEvent::Assigned { .. }) => None,
        };

        let result = loop {
            if !alive {
                break Err("the client disconnected".to_string());
            }
            tokio::select! {
                Some(event) = events.recv() => {
                    if let Some(event) = forward(event) {
                        alive = send(event).await;
                    }
                }
                result = &mut outcome => break result.unwrap_or_else(|_| Err("the job was cancelled".to_string())),
                () = tx.closed() => alive = false,
            }
        };
        if !alive {
            job.cancel.cancel();
        }
        // Segments that arrived together with the final result.
        while let Ok(event) = events.try_recv() {
            if let Some(event) = forward(event) {
                send(event).await;
            }
        }

        let transcript = result.map(|results| assemble(&job, results, context.notices.clone()));
        context.finish(&job, &transcript);
        let last = match (dialect, &transcript) {
            (Dialect::Native, Ok(t)) => sse_event("done", serde_json::to_value(t).unwrap_or_default()),
            (Dialect::Native, Err(e)) => sse_event("error", json!({ "error": e })),
            (Dialect::OpenAi, Ok(t)) => crate::openai::done_event(t),
            (Dialect::OpenAi, Err(e)) => crate::openai::error_event(e),
        };
        send(last).await;
        drop(context.guard);
    });

    Sse::new(ReceiverStream::new(rx).map(Ok)).keep_alive(KeepAlive::default())
}

#[cfg(test)]
mod tests {
    use super::*;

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
