//! Transcription results.

use serde::{Deserialize, Serialize};

/// One timed piece of text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Segment {
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
}

/// The final result of a peer for one job (or one part of a split job).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptResult {
    /// Language code detected or forced, e.g. "de".
    pub language: String,
    pub segments: Vec<Segment>,
    /// Wall-clock time the peer spent transcribing, in milliseconds.
    pub processing_ms: u64,
    /// Time from receiving the last audio chunk to the first segment.
    pub first_segment_ms: Option<u64>,
    /// Time from receiving the last audio chunk to sending this result. Peers up to
    /// version 0.1.0 do not report it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub peer_ms: Option<u64>,
}

impl TranscriptResult {
    /// The plain text of all segments.
    pub fn text(&self) -> String {
        join_segments(&self.segments)
    }
}

/// Joins segment texts into one string.
pub fn join_segments(segments: &[Segment]) -> String {
    segments
        .iter()
        .map(|s| s.text.trim())
        .filter(|t| !t.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Counts words the simple way: runs of non-whitespace characters.
pub fn count_words(text: &str) -> usize {
    text.split_whitespace().count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn results_of_older_peers_are_understood() {
        let old = r#"{"language":"de","segments":[],"processing_ms":5,"first_segment_ms":null}"#;
        let result: TranscriptResult = serde_json::from_str(old).unwrap();
        assert_eq!(result.peer_ms, None);
        assert_eq!(serde_json::to_string(&result).unwrap(), old);
    }

    #[test]
    fn joins_and_counts() {
        let segments = vec![
            Segment {
                start_ms: 0,
                end_ms: 1000,
                text: " Hello there.".into(),
            },
            Segment {
                start_ms: 1000,
                end_ms: 2000,
                text: "  ".into(),
            },
            Segment {
                start_ms: 2000,
                end_ms: 3000,
                text: "General Kenobi!".into(),
            },
        ];
        let text = join_segments(&segments);
        assert_eq!(text, "Hello there. General Kenobi!");
        assert_eq!(count_words(&text), 4);
    }
}
