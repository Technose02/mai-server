use std::{fmt::Display, path::PathBuf};

pub type Result<T> = core::result::Result<T, Error>;

#[derive(Debug)]
pub enum Error {
    NotAJsonFile(PathBuf),
    Archived(PathBuf),
    NotAGgufFile(PathBuf),
    UnsupportedGgufVersion(u32),
    MalformedGguf(String),
    IoError(std::io::Error),
    DeserializationError(String),
}

impl Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotAJsonFile(p) => write!(f, "the provided PathBuf {p:#?} is not a json-file"),
            Self::Archived(p) => write!(
                f,
                "the provided path {p:#?} is under an archived/ directory and is ignored"
            ),
            Self::NotAGgufFile(p) => write!(f, "the provided PathBuf {p:#?} is not a gguf-file"),
            Self::UnsupportedGgufVersion(v) => {
                write!(f, "unsupported gguf version {v} (expected 2 or 3)")
            }
            Self::MalformedGguf(text) => write!(f, "malformed gguf metadata: {text}"),
            Self::IoError(e) => write!(f, "nested io error: {e}"),
            Self::DeserializationError(text) => write!(f, "{text}"),
        }
    }
}

impl core::error::Error for Error {}
