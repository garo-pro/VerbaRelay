//! OpenAI-compatible audio endpoints.
//!
//! Tools written for OpenAI's Whisper API work with VerbaRelay when their base URL
//! points at `https://<server>/v1` and an API token is used as the API key.
//!
//! * `POST /v1/audio/transcriptions` and `POST /v1/audio/translations` (multipart):
//!   `file`, `model`, `language`, `response_format` (json, text, srt, vtt or
//!   verbose_json) and `stream`. `prompt`, `temperature` and
//!   `timestamp_granularities[]` are accepted and ignored. The VerbaRelay fields
//!   (`split`, `peer`, `peer_mode`, `exclude_peer`) work here too.
//! * `GET /v1/models`
//!
//! Tokens, rate limits, the model policy and scheduling are the same as for
//! `/api/v1/transcriptions`; only the request and response shapes differ.

use axum::Json;
use axum::extract::{Multipart, State};
use axum::http::{HeaderMap, HeaderValue, header};
use axum::response::sse::Event;
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};
use verbarelay_protocol::transcript::Segment;

use crate::api::{self, Dialect};
use crate::app::{ApiError, SharedState};
use crate::config::ServerConfig;
use crate::formats::{FinalTranscript, OutputFormat};

/// OpenAI's model name for Whisper. It stands for the server's default model.
const DEFAULT_ALIAS: &str = "whisper-1";

/// `POST /v1/audio/transcriptions`
pub async fn transcriptions(State(app): State<SharedState>, headers: HeaderMap, multipart: Multipart) -> Response {
    handle(app, headers, multipart, false)
        .await
        .unwrap_or_else(error_response)
}

/// `POST /v1/audio/translations`: transcribes and translates into English.
pub async fn translations(State(app): State<SharedState>, headers: HeaderMap, multipart: Multipart) -> Response {
    handle(app, headers, multipart, true)
        .await
        .unwrap_or_else(error_response)
}

/// `GET /v1/models`: the models a request may name.
pub async fn models(State(app): State<SharedState>, headers: HeaderMap) -> Response {
    if let Err(e) = api::authenticate(&app, &headers) {
        return error_response(e);
    }
    let config = &app.config;
    let mut names = vec![DEFAULT_ALIAS.to_string()];
    if config.models.allow_request_override {
        names.extend(config.allowed_models().into_iter().map(|m| m.name));
    } else {
        names.push(config.models.default.clone());
    }
    let data: Vec<Value> = names
        .into_iter()
        .map(|id| json!({ "id": id, "object": "model", "created": 0, "owned_by": "verbarelay" }))
        .collect();
    Json(json!({ "object": "list", "data": data })).into_response()
}

async fn handle(
    app: SharedState,
    headers: HeaderMap,
    multipart: Multipart,
    translate: bool,
) -> Result<Response, ApiError> {
    let admission = api::admit(&app, &headers)?;
    let mut fields = api::read_fields(multipart).await?;
    let format = ResponseFormat::parse(fields.response_format.as_deref())?;
    fields.translate |= translate;
    let translate = fields.translate;
    let (model, model_notice) = map_model(&app.config, fields.model.take());
    fields.model = model;
    let stream = fields.stream;
    if stream {
        // One part keeps the segments in order, so the deltas add up to the text.
        fields.split = Some(false);
    }

    let (mut context, handle) = api::start_job(app, admission, fields).await?;
    context.notices.extend(model_notice);
    if stream {
        let notices = context.notices.clone();
        let mut response = api::stream_response(context, handle, Dialect::OpenAi).into_response();
        api::add_notice_headers(&mut response, &notices);
        return Ok(response);
    }
    let transcript = api::wait_for(context, handle).await?;
    let mut response = format.render(&transcript, translate);
    api::add_notice_headers(&mut response, &transcript.notices);
    Ok(response)
}

/// Maps an OpenAI model name onto the server's models. `whisper-1` and unknown names
/// (other providers' names, `gpt-4o-transcribe`, ...) use the default model; known names,
/// also with a `whisper-` prefix, go through the normal model policy.
fn map_model(config: &ServerConfig, requested: Option<String>) -> (Option<String>, Option<String>) {
    let Some(name) = requested else {
        return (None, None);
    };
    if name == DEFAULT_ALIAS {
        return (None, None);
    }
    let known = std::iter::once(name.as_str())
        .chain(name.strip_prefix("whisper-"))
        .find(|n| config.model(n).is_some());
    match known {
        Some(n) => (Some(n.to_string()), None),
        None => (
            None,
            Some(format!(
                "The requested model '{name}' is not known to this server; its default model was used."
            )),
        ),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResponseFormat {
    Json,
    VerboseJson,
    Plain(OutputFormat),
}

impl ResponseFormat {
    fn parse(value: Option<&str>) -> Result<Self, ApiError> {
        let value = value.map(|v| v.trim().to_ascii_lowercase()).unwrap_or_default();
        Ok(match value.as_str() {
            "" | "json" => Self::Json,
            "verbose_json" => Self::VerboseJson,
            "text" => Self::Plain(OutputFormat::Text),
            "srt" => Self::Plain(OutputFormat::Srt),
            "vtt" => Self::Plain(OutputFormat::Vtt),
            other => {
                return Err(ApiError::bad_request(format!(
                    "response_format must be json, text, srt, verbose_json or vtt, got '{other}'"
                )));
            }
        })
    }

    fn render(self, t: &FinalTranscript, translate: bool) -> Response {
        match self {
            Self::Json => Json(json!({ "text": t.text, "usage": usage(t) })).into_response(),
            Self::VerboseJson => Json(verbose_json(t, translate)).into_response(),
            Self::Plain(format) => ([(header::CONTENT_TYPE, format.content_type())], t.render(format)).into_response(),
        }
    }
}

fn usage(t: &FinalTranscript) -> Value {
    json!({ "type": "duration", "seconds": t.duration_ms.div_ceil(1000) })
}

fn seconds(ms: u64) -> f64 {
    ms as f64 / 1000.0
}

/// OpenAI's `verbose_json`. Whisper.cpp's peers report no token-level details, so those
/// fields carry neutral values; `language` is the code ("en"), not OpenAI's "english".
fn verbose_json(t: &FinalTranscript, translate: bool) -> Value {
    let segments: Vec<Value> = t
        .segments
        .iter()
        .filter(|s| !s.text.trim().is_empty())
        .enumerate()
        .map(|(id, s)| {
            json!({
                "id": id,
                "seek": 0,
                "start": seconds(s.start_ms),
                "end": seconds(s.end_ms),
                "text": s.text,
                "tokens": [],
                "temperature": 0.0,
                "avg_logprob": 0.0,
                "compression_ratio": 0.0,
                "no_speech_prob": 0.0,
            })
        })
        .collect();
    json!({
        "task": if translate { "translate" } else { "transcribe" },
        "language": t.language,
        "duration": seconds(t.duration_ms),
        "text": t.text,
        "segments": segments,
        "usage": usage(t),
    })
}

/// Turns live segments into `transcript.text.delta` events that add up to the final text.
#[derive(Debug, Default)]
pub(crate) struct Deltas {
    started: bool,
    until_ms: u64,
}

impl Deltas {
    fn text(&mut self, segment: &Segment) -> Option<String> {
        let text = segment.text.trim();
        // A retry on another peer starts over; skip what was already sent.
        if text.is_empty() || segment.start_ms < self.until_ms {
            return None;
        }
        let delta = if self.started {
            format!(" {text}")
        } else {
            text.to_string()
        };
        self.started = true;
        self.until_ms = segment.end_ms;
        Some(delta)
    }

    pub fn event(&mut self, segment: &Segment) -> Option<Event> {
        self.text(segment)
            .map(|delta| data_event(&json!({ "type": "transcript.text.delta", "delta": delta })))
    }
}

/// OpenAI's stream events carry their type in the data, not in an `event:` line.
fn data_event(data: &Value) -> Event {
    Event::default().data(data.to_string())
}

pub(crate) fn done_event(t: &FinalTranscript) -> Event {
    data_event(&json!({ "type": "transcript.text.done", "text": t.text, "usage": usage(t) }))
}

pub(crate) fn error_event(message: &str) -> Event {
    data_event(&error_body(message, "server_error", None))
}

fn error_body(message: &str, kind: &str, code: Option<&str>) -> Value {
    json!({ "error": { "message": message, "type": kind, "param": null, "code": code } })
}

/// Answers an error in OpenAI's shape: `{"error": {"message", "type", "param", "code"}}`.
fn error_response(error: ApiError) -> Response {
    let (kind, code) = match error.status.as_u16() {
        401 => ("invalid_request_error", Some("invalid_api_key")),
        429 => ("requests", Some("rate_limit_exceeded")),
        400..=499 => ("invalid_request_error", None),
        _ => ("server_error", None),
    };
    let mut response = (error.status, Json(error_body(&error.message, kind, code))).into_response();
    if let Some(secs) = error.retry_after_secs {
        response
            .headers_mut()
            .insert(header::RETRY_AFTER, HeaderValue::from(secs));
    }
    response
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use axum::body::{Body, to_bytes};
    use axum::http::{Request, StatusCode};
    use tower::ServiceExt;
    use uuid::Uuid;

    use super::*;
    use crate::app::{AppState, router};
    use crate::auth;
    use crate::db::Db;
    use crate::scheduler::Scheduler;
    use crate::scheduler::tests::{spawn_fake_peer, test_config};

    fn segment(start_ms: u64, end_ms: u64, text: &str) -> Segment {
        Segment {
            start_ms,
            end_ms,
            text: text.into(),
        }
    }

    fn transcript() -> FinalTranscript {
        FinalTranscript::new(
            Uuid::nil(),
            vec![
                segment(0, 1500, " Hello there."),
                segment(1500, 2000, " "),
                segment(2000, 3200, " General Kenobi!"),
            ],
            "en".into(),
            None,
            3201,
            1,
            vec![],
        )
    }

    #[test]
    fn deltas_add_up_to_the_text_and_skip_a_retry() {
        let mut deltas = Deltas::default();
        let t = transcript();
        let mut text = String::new();
        for s in &t.segments {
            text.extend(deltas.text(s));
        }
        // Another peer starts over after a failure.
        assert_eq!(deltas.text(&segment(0, 1500, "Hello there.")), None);
        assert_eq!(text, t.text);
    }

    #[test]
    fn model_names_map_onto_the_catalog() {
        let config = test_config();
        assert_eq!(map_model(&config, None), (None, None));
        assert_eq!(map_model(&config, Some("whisper-1".into())), (None, None));
        assert_eq!(map_model(&config, Some("tiny".into())).0.as_deref(), Some("tiny"));
        assert_eq!(
            map_model(&config, Some("whisper-large-v3-turbo".into())).0.as_deref(),
            Some("large-v3-turbo")
        );
        let (model, notice) = map_model(&config, Some("gpt-4o-transcribe".into()));
        assert_eq!(model, None);
        assert!(notice.unwrap().contains("gpt-4o-transcribe"));
    }

    #[test]
    fn response_formats() {
        assert_eq!(ResponseFormat::parse(None).unwrap(), ResponseFormat::Json);
        assert_eq!(
            ResponseFormat::parse(Some(" Verbose_JSON")).unwrap(),
            ResponseFormat::VerboseJson
        );
        assert_eq!(
            ResponseFormat::parse(Some("srt")).unwrap(),
            ResponseFormat::Plain(OutputFormat::Srt)
        );
        assert!(ResponseFormat::parse(Some("diarized_json")).is_err());

        let v = verbose_json(&transcript(), true);
        assert_eq!(v["task"], "translate");
        assert_eq!(v["duration"], 3.201);
        assert_eq!(v["usage"]["seconds"], 4);
        assert_eq!(v["segments"].as_array().unwrap().len(), 2);
        assert_eq!(v["segments"][1]["id"], 1);
        assert_eq!(v["segments"][1]["start"], 2.0);
    }

    /// A mono 16 kHz WAV file.
    fn wav(samples: usize) -> Vec<u8> {
        let data_len = (samples * 2) as u32;
        let mut out = Vec::new();
        out.extend(b"RIFF");
        out.extend((36 + data_len).to_le_bytes());
        out.extend(b"WAVEfmt ");
        out.extend(16u32.to_le_bytes());
        out.extend(1u16.to_le_bytes()); // PCM
        out.extend(1u16.to_le_bytes()); // mono
        out.extend(16_000u32.to_le_bytes());
        out.extend(32_000u32.to_le_bytes());
        out.extend(2u16.to_le_bytes());
        out.extend(16u16.to_le_bytes());
        out.extend(b"data");
        out.extend(data_len.to_le_bytes());
        out.extend(std::iter::repeat_n([0x10u8, 0], samples).flatten());
        out
    }

    fn multipart(fields: &[(&str, &str)], file: Option<&[u8]>) -> (String, Vec<u8>) {
        let boundary = "verbarelay-test-boundary";
        let mut body = Vec::new();
        for (name, value) in fields {
            body.extend(
                format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").bytes(),
            );
        }
        if let Some(file) = file {
            body.extend(
                format!(
                    "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n"
                )
                .bytes(),
            );
            body.extend(file);
            body.extend(b"\r\n");
        }
        body.extend(format!("--{boundary}--\r\n").bytes());
        (format!("multipart/form-data; boundary={boundary}"), body)
    }

    struct Server {
        app: axum::Router,
        token: String,
    }

    fn server() -> Server {
        let config = test_config();
        let db = Arc::new(Db::open_in_memory().unwrap());
        let token = "test-token".to_string();
        db.insert_api_token(Uuid::new_v4(), "test", &auth::hash_token(&token), None)
            .unwrap();
        let scheduler = Scheduler::new(config.clone(), db.clone());
        tokio::spawn(scheduler.clone().run());
        spawn_fake_peer(&scheduler, 10.0, true);
        Server {
            app: router(AppState::new(config, db, scheduler)),
            token,
        }
    }

    impl Server {
        async fn post(
            &self,
            path: &str,
            fields: &[(&str, &str)],
            file: Option<&[u8]>,
        ) -> (StatusCode, HeaderMap, String) {
            let (content_type, body) = multipart(fields, file);
            let request = Request::post(path)
                .header(header::AUTHORIZATION, format!("Bearer {}", self.token))
                .header(header::CONTENT_TYPE, content_type)
                .body(Body::from(body))
                .unwrap();
            self.send(request).await
        }

        async fn send(&self, request: Request<Body>) -> (StatusCode, HeaderMap, String) {
            let response = self.app.clone().oneshot(request).await.unwrap();
            let status = response.status();
            let headers = response.headers().clone();
            let body = to_bytes(response.into_body(), usize::MAX).await.unwrap();
            (status, headers, String::from_utf8(body.to_vec()).unwrap())
        }
    }

    #[tokio::test]
    async fn transcription_round_trip_through_a_peer() {
        let server = server();
        let audio = wav(16_000);
        let path = "/v1/audio/transcriptions";

        let (status, _, body) = server.post(path, &[("model", "whisper-1")], Some(&audio)).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        // The fake peer answers with the number of samples it received.
        assert_eq!(
            v,
            json!({ "text": "16000", "usage": { "type": "duration", "seconds": 1 } })
        );

        let (status, headers, body) = server
            .post(
                path,
                &[("model", "gpt-4o-transcribe"), ("response_format", "text")],
                Some(&audio),
            )
            .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, "16000\n");
        assert!(headers.get("x-verbarelay-notice").is_some());

        let (status, _, body) = server
            .post(
                "/v1/audio/translations",
                &[("response_format", "verbose_json")],
                Some(&audio),
            )
            .await;
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["task"], "translate");
        assert_eq!(v["segments"][0]["text"], "16000");

        let (status, headers, body) = server.post(path, &[("stream", "true")], Some(&audio)).await;
        assert_eq!(status, StatusCode::OK);
        assert!(
            headers[header::CONTENT_TYPE]
                .to_str()
                .unwrap()
                .starts_with("text/event-stream")
        );
        let events: Vec<Value> = body
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .map(|d| serde_json::from_str(d).unwrap())
            .collect();
        assert_eq!(events[0], json!({ "type": "transcript.text.delta", "delta": "16000" }));
        assert_eq!(events.last().unwrap()["type"], "transcript.text.done");
        assert_eq!(events.last().unwrap()["text"], "16000");
    }

    #[tokio::test]
    async fn errors_and_models_use_openai_shapes() {
        let server = server();

        let request = Request::get("/v1/models").body(Body::empty()).unwrap();
        let (status, _, body) = server.send(request).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["error"]["code"], "invalid_api_key");

        let (status, _, body) = server
            .post("/v1/audio/transcriptions", &[("model", "whisper-1")], None)
            .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["error"]["type"], "invalid_request_error");
        assert!(v["error"]["message"].as_str().unwrap().contains("'file'"));

        let request = Request::get("/v1/models")
            .header(header::AUTHORIZATION, format!("Bearer {}", server.token))
            .body(Body::empty())
            .unwrap();
        let (status, _, body) = server.send(request).await;
        assert_eq!(status, StatusCode::OK);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["object"], "list");
        assert_eq!(v["data"][0]["id"], "whisper-1");
        assert!(v["data"].as_array().unwrap().iter().any(|m| m["id"] == "tiny"));
    }
}
