//! Core ML encoder models for Macs with Apple Silicon.
//!
//! The macOS engine is built with whisper.cpp's Core ML support. When a folder
//! `ggml-<model>-encoder.mlmodelc` sits next to `ggml-<model>.bin`, whisper.cpp
//! runs the encoder, the larger part of the work, through Core ML, which uses
//! the Neural Engine and the GPU; the decoder stays on Metal. Without the folder
//! it works exactly as before, so nothing changes until the download is done.
//!
//! Quantized models share the encoder of their base model (the quantization
//! suffix is dropped, the same rule whisper.cpp applies). The encoders come from
//! the same repository as the models and are checked against their SHA-256.
//!
//! The first load of a Core ML model compiles it for this Mac, which can take
//! several minutes for the large models; later loads take seconds. If the
//! encoder cannot be used, its folder is renamed to `<name>.disabled`, which
//! whisper.cpp ignores and which stops it from being downloaded again.

use std::path::{Path, PathBuf};

use anyhow::{Context, bail};
use verbarelay_protocol::messages::Backend;
use verbarelay_protocol::models::MODEL_BASE_URL;

use crate::config::ClientConfig;

/// (base model, sha256, size) of the zipped encoders in the model repository.
const ENCODERS: &[(&str, &str, u64)] = &[
    (
        "large-v3-turbo",
        "84bedfe895bd7b5de6e8e89a0803dfc5addf8c0c5bc4c937451716bf7cf7988a",
        1_173_393_014,
    ),
    (
        "large-v3",
        "47837be7594a29429ec08620043390c4d6d467f8bd362df09e9390ace76a55a4",
        1_175_711_232,
    ),
    (
        "medium",
        "79b0b8d436d47d3f24dd3afc91f19447dd686a4f37521b2f6d9c30a642133fbd",
        567_829_413,
    ),
    (
        "medium.en",
        "cdc44fee3c62b5743913e3147ed75f4e8ecfb52dd7a0f0f7387094b406ff0ee6",
        566_993_085,
    ),
    (
        "small",
        "de43fb9fed471e95c19e60ae67575c2bf09e8fb607016da171b06ddad313988b",
        163_083_239,
    ),
    (
        "small.en",
        "b2ef1c506378b825b4b4341979a93e1656b5d6c129f17114cfb8fb78aabc2f89",
        162_952_446,
    ),
    (
        "base",
        "7e6ab77041942572f239b5b602f8aaa1c3ed29d73e3d8f20abea03a773541089",
        37_922_638,
    ),
    (
        "base.en",
        "8cf860309e2449e2bdc8be834cf838ab2565747ecc8c0ef914ef5975115e192b",
        37_950_917,
    ),
    (
        "tiny",
        "c88cbd2648e1f5415092bcf5256add463a0f19943e6938f46e8d4ffdebd47739",
        15_037_446,
    ),
    (
        "tiny.en",
        "82b32eef73c94bb0c432a776a047b757d9525c26d84038a15d8798d7c8d1ee58",
        15_034_655,
    ),
];

/// A downloadable encoder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncoderSpec {
    pub base: &'static str,
    pub sha256: &'static str,
    pub size: u64,
}

impl EncoderSpec {
    /// Folder whisper.cpp looks for next to the model.
    pub fn dir_name(&self) -> String {
        format!("ggml-{}-encoder.mlmodelc", self.base)
    }

    fn archive_name(&self) -> String {
        format!("{}.zip", self.dir_name())
    }

    pub fn url(&self) -> String {
        format!("{MODEL_BASE_URL}/{}", self.archive_name())
    }
}

/// Drops a quantization suffix such as "-q5_0", as whisper.cpp does.
pub fn base_name(model: &str) -> &str {
    if let Some(pos) = model.rfind('-') {
        let suffix = &model.as_bytes()[pos..];
        if suffix.len() == 5 && suffix[1] == b'q' && suffix[3] == b'_' {
            return &model[..pos];
        }
    }
    model
}

/// The encoder for a model, if the repository has one.
pub fn find(model: &str) -> Option<EncoderSpec> {
    let base = base_name(model);
    ENCODERS
        .iter()
        .find(|(name, _, _)| *name == base)
        .map(|&(base, sha256, size)| EncoderSpec { base, sha256, size })
}

/// Whether this client should use Core ML encoders: on macOS with the Metal backend,
/// unless switched off in the configuration.
pub fn enabled(config: &ClientConfig) -> bool {
    cfg!(target_os = "macos") && config.core_ml && config.backend == Backend::Metal
}

/// The encoder folder whisper.cpp loads for a model file (same rule as
/// `whisper_get_coreml_path_encoder`).
pub fn encoder_path(model_path: &Path) -> PathBuf {
    let stem = model_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    model_path.with_file_name(format!("{}-encoder.mlmodelc", base_name(&stem)))
}

fn disabled_path(model_path: &Path) -> PathBuf {
    let mut name = encoder_path(model_path).into_os_string();
    name.push(".disabled");
    PathBuf::from(name)
}

/// Whether whisper.cpp will find an encoder for this model.
pub fn present(model_path: &Path) -> bool {
    encoder_path(model_path).is_dir()
}

/// Whether the encoder for this model was set aside because it failed.
pub fn disabled(model_path: &Path) -> bool {
    disabled_path(model_path).exists()
}

/// Sets the encoder aside so whisper.cpp runs without it and it is not fetched again.
pub fn disable(model_path: &Path) {
    let from = encoder_path(model_path);
    let to = disabled_path(model_path);
    let _ = std::fs::remove_dir_all(&to);
    if let Err(e) = std::fs::rename(&from, &to) {
        tracing::warn!(path = %from.display(), "setting the Core ML encoder aside failed: {e}");
    }
}

/// Downloads and unpacks the encoder into `models_dir`. Returns its folder.
pub async fn download(client: &reqwest::Client, models_dir: &Path, spec: &EncoderSpec) -> anyhow::Result<PathBuf> {
    let archive = models_dir.join(spec.archive_name());
    crate::models::download_verified(client, &spec.url(), spec.sha256, &archive).await?;
    let dir_name = spec.dir_name();
    let staging = models_dir.join(format!(".{dir_name}.staging"));
    let target = models_dir.join(&dir_name);
    let unpacked = {
        let (archive, staging, target, dir_name) = (archive.clone(), staging.clone(), target.clone(), dir_name.clone());
        tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
            let _ = std::fs::remove_dir_all(&staging);
            crate::release::extract_zip(&archive, &staging).context("unpacking the Core ML encoder")?;
            let inner = staging.join(&dir_name);
            if !inner.is_dir() {
                bail!("the Core ML archive has no folder {dir_name}");
            }
            let _ = std::fs::remove_dir_all(&target);
            std::fs::rename(&inner, &target)?;
            Ok(())
        })
        .await?
    };
    let _ = tokio::fs::remove_dir_all(&staging).await;
    let _ = tokio::fs::remove_file(&archive).await;
    unpacked?;
    Ok(target)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantized_models_share_the_base_encoder() {
        assert_eq!(base_name("large-v3-turbo-q5_0"), "large-v3-turbo");
        assert_eq!(base_name("small-q8_0"), "small");
        assert_eq!(base_name("large-v3-turbo"), "large-v3-turbo");
        assert_eq!(base_name("medium.en"), "medium.en");
        assert_eq!(find("large-v3-turbo-q8_0").unwrap().base, "large-v3-turbo");
        assert!(find("large-v1").is_none());
    }

    #[test]
    fn encoder_sits_next_to_the_model() {
        let model = Path::new("/models/ggml-large-v3-turbo-q5_0.bin");
        assert_eq!(
            encoder_path(model),
            Path::new("/models/ggml-large-v3-turbo-encoder.mlmodelc")
        );
        assert_eq!(
            disabled_path(model),
            Path::new("/models/ggml-large-v3-turbo-encoder.mlmodelc.disabled")
        );
        assert_eq!(
            find("large-v3-turbo").unwrap().url(),
            format!("{MODEL_BASE_URL}/ggml-large-v3-turbo-encoder.mlmodelc.zip")
        );
    }

    #[test]
    fn every_catalog_model_with_an_encoder_matches_its_file_name() {
        for model in verbarelay_protocol::models::catalog() {
            if let Some(spec) = find(&model.name) {
                let path = Path::new("/m").join(model.file_name());
                assert_eq!(
                    encoder_path(&path),
                    Path::new("/m").join(spec.dir_name()),
                    "{}",
                    model.name
                );
            }
        }
    }
}
