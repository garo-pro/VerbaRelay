//! OpenAI compatible endpoints, so OpenAI SDKs and tools can use the server as base URL.
//!
//! * `POST /v1/audio/transcriptions` and `POST /v1/audio/translations` (multipart/form-data)
//! * `GET /v1/models`
//!
//! They use the same API tokens, rate limits, model policy and scheduler as `/api/v1`.
//! OpenAI model names (`whisper-1`, `gpt-4o-transcribe`, ...) stand for the server's
//! default model. `prompt`, `temperature` and the other tuning fields are accepted and
//! ignored. Served only with `[openai] enabled = true`.

use std::convert::Infallible;
use std::time::Instant;

use axum::Json;
use axum::extract::{Multipart, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::StreamExt;
use tokio_stream::wrappers::ReceiverStream;
use verbarelay_protocol::transcript::Segment;

use crate::api::{self, JobContext, Submission};
use crate::app::{ApiError, SharedState};
use crate::formats::{FinalTranscript, OutputFormat};
use crate::scheduler::{JobEvent, JobHandle, PeerFilter};

/// An error in OpenAI's shape: `{"error": {"message", "type", "param", "code"}}`.
pub struct OpenAiError(ApiError);

impl From<ApiError> for OpenAiError {
    fn from(error: ApiError) -> Self {
        Self(error)
    }
}

impl IntoResponse for OpenAiError {
    fn into_response(self) -> Response {
        let ApiError {
            status,
            message,
            retry_after_secs,
        } = self.0;
        let (kind, code) = match status {
            StatusCode::UNAUTHORIZED => ("invalid_request_error", Some("invalid_api_key")),
            StatusCode::TOO_MANY_REQUESTS => ("rate_limit_error", Some("rate_limit_exceeded")),
            s if s.is_server_error() => ("server_error", None),
            _ => ("invalid_request_error", None),
        };
        let body = json!({ "error": { "message": message, "type": kind, "param": null, "code": code } });
        let mut response = (status, Json(body)).into_response();
        if let Some(secs) = retry_after_secs
            && let Ok(value) = secs.to_string().parse()
        {
            response.headers_mut().insert(header::RETRY_AFTER, value);
        }
        response
    }
}

/// Model names of OpenAI's speech-to-text API; they mean "the server's default model".
fn is_openai_model(name: &str) -> bool {
    name == "whisper-1" || name.starts_with("gpt-")
}

/// `GET /v1/models`
pub async fn models(State(app): State<SharedState>, headers: HeaderMap) -> Result<Json<Value>, OpenAiError> {
    api::authenticate(&app, &headers)?;
    let model = |id: &str| json!({ "id": id, "object": "model", "created": 0, "owned_by": "verbarelay" });
    let mut data = vec![model("whisper-1")];
    data.extend(app.config.allowed_models().iter().map(|m| model(&m.name)));
    Ok(Json(json!({ "object": "list", "data": data })))
}

/// Response formats of OpenAI's audio API.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResponseFormat {
    Json,
    VerboseJson,
    Text,
    Srt,
    Vtt,
}

impl ResponseFormat {
    fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "json" => Some(Self::Json),
            "verbose_json" => Some(Self::VerboseJson),
            "text" => Some(Self::Text),
            "srt" => Some(Self::Srt),
            "vtt" => Some(Self::Vtt),
            _ => None,
        }
    }
}

#[derive(Default)]
struct Fields {
    file: Option<(Vec<u8>, Option<String>)>,
    model: Option<String>,
    language: Option<String>,
    response_format: Option<String>,
    stream: bool,
}

async fn read_fields(mut multipart: Multipart) -> Result<Fields, ApiError> {
    let mut fields = Fields::default();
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
        let value = value.trim();
        match name.as_str() {
            "model" if !value.is_empty() => fields.model = Some(value.to_string()),
            "language" if !value.is_empty() => fields.language = Some(value.to_ascii_lowercase()),
            "response_format" if !value.is_empty() => fields.response_format = Some(value.to_string()),
            "stream" => fields.stream = api::parse_bool(value)?,
            // prompt, temperature, timestamp_granularities[], include[], chunking_strategy, ...
            _ => {}
        }
    }
    Ok(fields)
}

/// `POST /v1/audio/transcriptions`
pub async fn transcriptions(
    State(app): State<SharedState>,
    headers: HeaderMap,
    multipart: Multipart,
) -> Result<Response, OpenAiError> {
    handle(app, headers, multipart, false).await
}

/// `POST /v1/audio/translations` (into English)
pub async fn translations(
    State(app): State<SharedState>,
    headers: HeaderMap,
    multipart: Multipart,
) -> Result<Response, OpenAiError> {
    handle(app, headers, multipart, true).await
}

async fn handle(
    app: SharedState,
    headers: HeaderMap,
    multipart: Multipart,
    translate: bool,
) -> Result<Response, OpenAiError> {
    let started = Instant::now();
    let created_at = crate::db::now();
    let (token_id, guard) = api::admit(&app, &headers)?;

    let fields = read_fields(multipart).await?;
    let (data, file_name) = fields
        .file
        .ok_or_else(|| ApiError::bad_request("the 'file' field is required"))?;
    let format = match fields.response_format.as_deref() {
        None => ResponseFormat::Json,
        Some(f) => ResponseFormat::parse(f)
            .ok_or_else(|| ApiError::bad_request("response_format must be json, verbose_json, text, srt or vtt"))?,
    };
    // Translations have no language field in OpenAI's API; the source language is detected.
    let language = if translate {
        None
    } else {
        api::validate_language(fields.language)?
    };
    let requested = fields.model.as_deref().filter(|m| !is_openai_model(m));
    let (model, notices, override_rejected) = api::resolve_model(&app, requested)?;

    let submission = Submission {
        data,
        file_name,
        model,
        language,
        translate,
        // Streamed text has to arrive in order, which split recordings cannot guarantee.
        split: !fields.stream,
        peers: PeerFilter::default(),
        notices,
        override_rejected,
    };
    let (context, handle) = api::submit(app, token_id, guard, started, created_at, submission).await?;
    if fields.stream {
        return Ok(stream_response(context, handle).into_response());
    }
    let (transcript, timing) = api::wait_for(context, handle)
        .await
        .map_err(|e| ApiError::new(StatusCode::BAD_GATEWAY, e))?;
    let mut response = render(&transcript, format, translate);
    response.headers_mut().insert(api::SERVER_TIMING, timing);
    api::notice_headers(&mut response, &transcript.notices);
    Ok(response)
}

fn usage(transcript: &FinalTranscript) -> Value {
    json!({ "type": "duration", "seconds": transcript.duration_ms.div_ceil(1000) })
}

fn render(transcript: &FinalTranscript, format: ResponseFormat, translate: bool) -> Response {
    let text = |format: OutputFormat| {
        (
            [(header::CONTENT_TYPE, format.content_type())],
            transcript.render(format),
        )
            .into_response()
    };
    match format {
        ResponseFormat::Json => Json(json!({ "text": transcript.text, "usage": usage(transcript) })).into_response(),
        ResponseFormat::VerboseJson => Json(verbose_json(transcript, translate)).into_response(),
        ResponseFormat::Text => text(OutputFormat::Text),
        ResponseFormat::Srt => text(OutputFormat::Srt),
        ResponseFormat::Vtt => text(OutputFormat::Vtt),
    }
}

fn verbose_json(transcript: &FinalTranscript, translate: bool) -> Value {
    let segments: Vec<Value> = transcript
        .segments
        .iter()
        .filter(|s| !s.text.trim().is_empty())
        .enumerate()
        .map(|(id, s)| {
            json!({
                "id": id,
                "seek": 0,
                "start": s.start_ms as f64 / 1000.0,
                "end": s.end_ms as f64 / 1000.0,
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
        "language": language_name(&transcript.language),
        "duration": transcript.duration_ms as f64 / 1000.0,
        "text": transcript.text,
        "segments": segments,
        "usage": usage(transcript),
    })
}

fn data_event(data: Value) -> Event {
    Event::default().data(data.to_string())
}

/// Turns live segments into `transcript.text.delta` texts that add up to the final text.
#[derive(Debug, Default)]
struct Deltas {
    started: bool,
    sent_until_ms: u64,
}

impl Deltas {
    fn text(&mut self, segment: &Segment) -> Option<String> {
        let text = segment.text.trim();
        // A part that fails and is retried on another peer starts over from its beginning;
        // skip what was already sent. Streamed jobs are a single part, so times only grow.
        if text.is_empty() || segment.start_ms < self.sent_until_ms {
            return None;
        }
        // Segment texts are joined with single spaces, like the final text.
        let delta = if std::mem::replace(&mut self.started, true) {
            format!(" {text}")
        } else {
            text.to_string()
        };
        self.sent_until_ms = segment.end_ms;
        Some(delta)
    }

    fn event(&mut self, event: JobEvent) -> Option<Event> {
        let JobEvent::Segment { segment, .. } = event else {
            return None;
        };
        self.text(&segment)
            .map(|delta| data_event(json!({ "type": "transcript.text.delta", "delta": delta })))
    }
}

/// OpenAI's transcript stream: `transcript.text.delta` events, then `transcript.text.done`.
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
        let mut deltas = Deltas::default();
        let mut alive = true;
        let result = loop {
            if !alive {
                break Err("the client disconnected".to_string());
            }
            tokio::select! {
                Some(event) = events.recv() => {
                    if let Some(event) = deltas.event(event) {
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
        while let Ok(event) = events.try_recv() {
            if let Some(event) = deltas.event(event) {
                send(event).await;
            }
        }

        let transcript = result.map(|results| api::assemble(&job, results, context.notices().to_vec()));
        context.finish(&job, &transcript);
        match &transcript {
            Ok(t) => {
                send(data_event(
                    json!({ "type": "transcript.text.done", "text": t.text, "usage": usage(t) }),
                ))
                .await
            }
            Err(e) => {
                send(data_event(
                    json!({ "type": "error", "error": { "message": e, "type": "server_error" } }),
                ))
                .await
            }
        };
        drop(context);
    });

    Sse::new(ReceiverStream::new(rx).map(Ok)).keep_alive(KeepAlive::default())
}

/// Whisper's language names, which OpenAI's `verbose_json` reports instead of codes.
const LANGUAGES: &[(&str, &str)] = &[
    ("en", "english"),
    ("zh", "chinese"),
    ("de", "german"),
    ("es", "spanish"),
    ("ru", "russian"),
    ("ko", "korean"),
    ("fr", "french"),
    ("ja", "japanese"),
    ("pt", "portuguese"),
    ("tr", "turkish"),
    ("pl", "polish"),
    ("ca", "catalan"),
    ("nl", "dutch"),
    ("ar", "arabic"),
    ("sv", "swedish"),
    ("it", "italian"),
    ("id", "indonesian"),
    ("hi", "hindi"),
    ("fi", "finnish"),
    ("vi", "vietnamese"),
    ("he", "hebrew"),
    ("uk", "ukrainian"),
    ("el", "greek"),
    ("ms", "malay"),
    ("cs", "czech"),
    ("ro", "romanian"),
    ("da", "danish"),
    ("hu", "hungarian"),
    ("ta", "tamil"),
    ("no", "norwegian"),
    ("th", "thai"),
    ("ur", "urdu"),
    ("hr", "croatian"),
    ("bg", "bulgarian"),
    ("lt", "lithuanian"),
    ("la", "latin"),
    ("mi", "maori"),
    ("ml", "malayalam"),
    ("cy", "welsh"),
    ("sk", "slovak"),
    ("te", "telugu"),
    ("fa", "persian"),
    ("lv", "latvian"),
    ("bn", "bengali"),
    ("sr", "serbian"),
    ("az", "azerbaijani"),
    ("sl", "slovenian"),
    ("kn", "kannada"),
    ("et", "estonian"),
    ("mk", "macedonian"),
    ("br", "breton"),
    ("eu", "basque"),
    ("is", "icelandic"),
    ("hy", "armenian"),
    ("ne", "nepali"),
    ("mn", "mongolian"),
    ("bs", "bosnian"),
    ("kk", "kazakh"),
    ("sq", "albanian"),
    ("sw", "swahili"),
    ("gl", "galician"),
    ("mr", "marathi"),
    ("pa", "punjabi"),
    ("si", "sinhala"),
    ("km", "khmer"),
    ("sn", "shona"),
    ("yo", "yoruba"),
    ("so", "somali"),
    ("af", "afrikaans"),
    ("oc", "occitan"),
    ("ka", "georgian"),
    ("be", "belarusian"),
    ("tg", "tajik"),
    ("sd", "sindhi"),
    ("gu", "gujarati"),
    ("am", "amharic"),
    ("yi", "yiddish"),
    ("lo", "lao"),
    ("uz", "uzbek"),
    ("fo", "faroese"),
    ("ht", "haitian creole"),
    ("ps", "pashto"),
    ("tk", "turkmen"),
    ("nn", "nynorsk"),
    ("mt", "maltese"),
    ("sa", "sanskrit"),
    ("lb", "luxembourgish"),
    ("my", "myanmar"),
    ("bo", "tibetan"),
    ("tl", "tagalog"),
    ("mg", "malagasy"),
    ("as", "assamese"),
    ("tt", "tatar"),
    ("haw", "hawaiian"),
    ("ln", "lingala"),
    ("ha", "hausa"),
    ("ba", "bashkir"),
    ("jw", "javanese"),
    ("su", "sundanese"),
    ("yue", "cantonese"),
];

/// The Whisper name of a language code; unknown codes are returned unchanged.
fn language_name(code: &str) -> String {
    LANGUAGES
        .iter()
        .find(|(c, _)| *c == code)
        .map_or_else(|| code.to_string(), |(_, name)| (*name).to_string())
}

#[cfg(test)]
mod tests {
    use axum::body::to_bytes;
    use uuid::Uuid;

    use super::*;

    fn transcript() -> FinalTranscript {
        let segments = vec![
            Segment {
                start_ms: 0,
                end_ms: 1500,
                text: " Hello world.".into(),
            },
            Segment {
                start_ms: 1500,
                end_ms: 1600,
                text: " ".into(),
            },
            Segment {
                start_ms: 1600,
                end_ms: 2500,
                text: " Second line".into(),
            },
        ];
        FinalTranscript::new(Uuid::nil(), segments, "en".into(), None, 2_500, 1, vec![])
    }

    async fn body(response: Response) -> String {
        String::from_utf8(to_bytes(response.into_body(), usize::MAX).await.unwrap().to_vec()).unwrap()
    }

    #[test]
    fn deltas_add_up_to_the_text_and_skip_a_retry() {
        let t = transcript();
        let mut deltas = Deltas::default();
        let mut text: String = t.segments[..2].iter().filter_map(|s| deltas.text(s)).collect();
        // The peer fails after two segments; another peer starts the part over.
        text.extend(t.segments.iter().filter_map(|s| deltas.text(s)));
        assert_eq!(text, t.text);
    }

    #[test]
    fn openai_model_names_mean_the_default_model() {
        assert!(is_openai_model("whisper-1"));
        assert!(is_openai_model("gpt-4o-mini-transcribe"));
        assert!(!is_openai_model("large-v3"));
    }

    #[tokio::test]
    async fn json_and_verbose_json_match_openai() {
        let t = transcript();
        let json: Value = serde_json::from_str(&body(render(&t, ResponseFormat::Json, false)).await).unwrap();
        assert_eq!(json["text"], "Hello world. Second line");
        assert_eq!(json["usage"]["seconds"], 3);

        let verbose: Value = serde_json::from_str(&body(render(&t, ResponseFormat::VerboseJson, true)).await).unwrap();
        assert_eq!(verbose["task"], "translate");
        assert_eq!(verbose["language"], "english");
        assert_eq!(verbose["duration"], 2.5);
        let segments = verbose["segments"].as_array().unwrap();
        assert_eq!(segments.len(), 2);
        assert_eq!(segments[1]["id"], 1);
        assert_eq!(segments[1]["start"], 1.6);

        assert_eq!(
            body(render(&t, ResponseFormat::Text, false)).await,
            "Hello world. Second line\n"
        );
        assert!(body(render(&t, ResponseFormat::Vtt, false)).await.starts_with("WEBVTT"));
    }

    #[tokio::test]
    async fn errors_use_the_openai_shape() {
        let response = OpenAiError::from(ApiError::unauthorized()).into_response();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        let json: Value = serde_json::from_str(&body(response).await).unwrap();
        assert_eq!(json["error"]["code"], "invalid_api_key");
        assert_eq!(json["error"]["message"], "missing or invalid token");

        let response =
            OpenAiError::from(ApiError::too_many("slow down", std::time::Duration::from_secs(3))).into_response();
        assert_eq!(response.headers()[header::RETRY_AFTER], "3");
    }

    #[test]
    fn formats_and_languages() {
        assert_eq!(ResponseFormat::parse("verbose_json"), Some(ResponseFormat::VerboseJson));
        assert_eq!(ResponseFormat::parse("diarized_json"), None);
        assert_eq!(language_name("de"), "german");
        assert_eq!(language_name("xx"), "xx");
    }
}
