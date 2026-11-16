//! Minimal, dependency-free GGUF header reader.
//!
//! Purpose: derive model metadata (`n_params`, `size`, `n_embd`, `n_ctx_train`, `n_vocab`,
//! `n_layer`) from the file itself, so it never has to be stored in a config file and can
//! never drift from the weights that are actually on disk.
//!
//! Only the metadata section and the tensor-info table are read; tensor data is never touched.
//! Split GGUF files (`<name>-00001-of-00003.gguf`) are handled: metadata comes from the first
//! shard, the parameter count and the size are summed over all shards (a split file stores only
//! the tensor infos of its own shards - the first shard may contain none at all).

use crate::{Error, Result};
use std::{
    collections::HashMap,
    fs::File,
    io::{BufReader, Read},
    path::{Path, PathBuf},
};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
/// Guard against corrupt length prefixes: metadata strings are short.
const MAX_METADATA_STRING_BYTES: u64 = 1 << 20;
/// Guard against corrupt array counts while walking the tokenizer tables.
const MAX_METADATA_ARRAY_ENTRIES: u64 = 1 << 20;

const GGUF_TYPE_UINT8: u32 = 0;
const GGUF_TYPE_INT8: u32 = 1;
const GGUF_TYPE_UINT16: u32 = 2;
const GGUF_TYPE_INT16: u32 = 3;
const GGUF_TYPE_UINT32: u32 = 4;
const GGUF_TYPE_INT32: u32 = 5;
const GGUF_TYPE_FLOAT32: u32 = 6;
const GGUF_TYPE_BOOL: u32 = 7;
const GGUF_TYPE_STRING: u32 = 8;
const GGUF_TYPE_ARRAY: u32 = 9;
const GGUF_TYPE_UINT64: u32 = 10;
const GGUF_TYPE_INT64: u32 = 11;
const GGUF_TYPE_FLOAT64: u32 = 12;

#[derive(Debug, Clone, PartialEq)]
pub struct GgufMeta {
    pub arch: String,
    pub n_layer: u64,
    pub n_ctx_train: u64,
    pub n_embd: u64,
    pub n_vocab: u64,
    /// Sum of all tensor element counts (shards added up).
    pub n_params: u64,
    /// Sum of the on-disk sizes of all shards.
    pub size: u64,
    pub split_count: u32,
}

impl GgufMeta {
    pub fn read(path: &Path) -> Result<Self> {
        let header = ShardHeader::read(path)?;
        let split_count = header.split_count.max(1);

        let (mut n_params, mut size) = (header.n_params, header.size);
        for shard in 2..=split_count {
            let shard_path = shard_path(path, shard);
            match ShardHeader::read(&shard_path) {
                Ok(s) => {
                    n_params = n_params.saturating_add(s.n_params);
                    size = size.saturating_add(s.size);
                }
                Err(error) => {
                    // A missing/corrupt shard must not hide the model - llama.cpp fails loudly on
                    // load - but the numbers would silently be too small, so say so.
                    tracing::warn!(
                        "gguf split shard '{}' could not be read ({error}); n_params/size are incomplete",
                        shard_path.display()
                    );
                }
            }
        }

        Ok(Self {
            arch: header.arch,
            n_layer: header.n_layer,
            n_ctx_train: header.n_ctx_train,
            n_embd: header.n_embd,
            n_vocab: header.n_vocab,
            n_params,
            size,
            split_count,
        })
    }
}

#[derive(Debug, Default)]
struct ShardHeader {
    arch: String,
    n_layer: u64,
    n_ctx_train: u64,
    n_embd: u64,
    n_vocab: u64,
    n_params: u64,
    size: u64,
    split_count: u32,
}

#[derive(Debug)]
enum MetaValue {
    U64(u64),
    Str(String),
}

impl ShardHeader {
    fn read(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(Error::IoError)?;
        let size = file.metadata().map_err(Error::IoError)?.len();
        let mut r = BufReader::new(file);

        let mut magic = [0u8; 4];
        r.read_exact(&mut magic).map_err(Error::IoError)?;
        if &magic != GGUF_MAGIC {
            return Err(Error::NotAGgufFile(path.to_path_buf()));
        }

        let version = read_u32(&mut r)?;
        if !(2..=3).contains(&version) {
            return Err(Error::UnsupportedGgufVersion(version));
        }

        let tensor_count = read_u64(&mut r)?;
        let kv_count = read_u64(&mut r)?;

        let mut scalars: HashMap<String, MetaValue> = HashMap::new();
        let mut n_vocab = 0u64;

        for _ in 0..kv_count {
            let key = read_string(&mut r)?;
            let value_type = read_u32(&mut r)?;

            if value_type == GGUF_TYPE_ARRAY {
                let entry_type = read_u32(&mut r)?;
                let count = read_u64(&mut r)?;
                if count > MAX_METADATA_ARRAY_ENTRIES {
                    return Err(Error::MalformedGguf(format!(
                        "{key}: array of {count} entries is implausible"
                    )));
                }
                if key == "tokenizer.ggml.tokens" {
                    n_vocab = count;
                }
                skip_array(&mut r, entry_type, count)?;
            } else if let Some(value) = read_scalar(&mut r, value_type)? {
                scalars.insert(key, value);
            }
        }

        // Tensor info table: name, n_dims, dims[], ggml_type, offset.
        let mut n_params = 0u64;
        for _ in 0..tensor_count {
            let _name = read_string(&mut r)?;
            let n_dims = read_u32(&mut r)?;
            let mut elements = 1u64;
            for _ in 0..n_dims {
                elements = elements.saturating_mul(read_u64(&mut r)?);
            }
            let _ggml_type = read_u32(&mut r)?;
            let _offset = read_u64(&mut r)?;
            n_params = n_params.saturating_add(elements);
        }

        let arch = match scalars.get("general.architecture") {
            Some(MetaValue::Str(arch)) => arch.clone(),
            _ => String::new(),
        };

        let num = |suffix: &str| -> u64 {
            if arch.is_empty() {
                return 0;
            }
            match scalars.get(&format!("{arch}.{suffix}")) {
                Some(MetaValue::U64(v)) => *v,
                _ => 0,
            }
        };

        let split_count = match scalars.get("split.count") {
            Some(MetaValue::U64(v)) => (*v).min(u32::MAX as u64) as u32,
            _ => 1,
        };

        Ok(Self {
            n_layer: num("block_count"),
            n_ctx_train: num("context_length"),
            n_embd: num("embedding_length"),
            n_vocab,
            n_params,
            size,
            split_count,
            arch,
        })
    }
}

/// `<stem>-00001-of-00003.gguf` -> `<stem>-00002-of-00003.gguf`
fn shard_path(path: &Path, shard: u32) -> PathBuf {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("gguf");
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or_default();

    // llama.cpp names splits `<prefix>-<shard:05>-of-<total:05>.gguf`
    let Some((left, total)) = stem.rsplit_once("-of-") else {
        return path.to_path_buf();
    };
    let Some((prefix, shard_number)) = left.rsplit_once('-') else {
        return path.to_path_buf();
    };
    let is_number = |value: &str| !value.is_empty() && value.chars().all(|c| c.is_ascii_digit());
    if !is_number(shard_number) || !is_number(total) {
        return path.to_path_buf();
    }

    path.with_file_name(format!("{prefix}-{shard:05}-of-{total}.{ext}"))
}

fn read_exact<const N: usize, R: Read>(r: &mut R) -> Result<[u8; N]> {
    let mut buf = [0u8; N];
    r.read_exact(&mut buf).map_err(Error::IoError)?;
    Ok(buf)
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    Ok(u32::from_le_bytes(read_exact::<4, _>(r)?))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    Ok(u64::from_le_bytes(read_exact::<8, _>(r)?))
}

fn read_string<R: Read>(r: &mut R) -> Result<String> {
    let len = read_u64(r)?;
    if len > MAX_METADATA_STRING_BYTES {
        return Err(Error::MalformedGguf(format!(
            "string of {len} bytes is implausible"
        )));
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf).map_err(Error::IoError)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

/// Reads scalar metadata values. Returns `None` for types we do not need, but always
/// consumes the value so the reader stays aligned.
fn read_scalar<R: Read>(r: &mut R, value_type: u32) -> Result<Option<MetaValue>> {
    let value = match value_type {
        GGUF_TYPE_UINT8 | GGUF_TYPE_BOOL => Some(MetaValue::U64(read_exact::<1, _>(r)?[0] as u64)),
        GGUF_TYPE_INT8 => Some(MetaValue::U64(read_exact::<1, _>(r)?[0] as i8 as u64)),
        GGUF_TYPE_UINT16 => Some(MetaValue::U64(
            u16::from_le_bytes(read_exact::<2, _>(r)?) as u64
        )),
        GGUF_TYPE_INT16 => Some(MetaValue::U64(
            i16::from_le_bytes(read_exact::<2, _>(r)?) as u64
        )),
        GGUF_TYPE_UINT32 => Some(MetaValue::U64(read_u32(r)? as u64)),
        GGUF_TYPE_INT32 => Some(MetaValue::U64(
            i32::from_le_bytes(read_exact::<4, _>(r)?) as u64
        )),
        GGUF_TYPE_FLOAT32 => {
            let _ = read_exact::<4, _>(r)?;
            None
        }
        GGUF_TYPE_UINT64 => Some(MetaValue::U64(read_u64(r)?)),
        GGUF_TYPE_INT64 => Some(MetaValue::U64(
            i64::from_le_bytes(read_exact::<8, _>(r)?) as u64
        )),
        GGUF_TYPE_FLOAT64 => {
            let _ = read_exact::<8, _>(r)?;
            None
        }
        GGUF_TYPE_STRING => Some(MetaValue::Str(read_string(r)?)),
        GGUF_TYPE_ARRAY => {
            return Err(Error::MalformedGguf(
                "nested arrays are not valid gguf metadata".into(),
            ));
        }
        other => {
            return Err(Error::MalformedGguf(format!(
                "unknown metadata value type {other}"
            )));
        }
    };
    Ok(value)
}

fn skip_array<R: Read>(r: &mut R, entry_type: u32, count: u64) -> Result<()> {
    match entry_type {
        GGUF_TYPE_STRING => {
            for _ in 0..count {
                let len = read_u64(r)?;
                skip_bytes(r, len)?;
            }
            Ok(())
        }
        GGUF_TYPE_ARRAY => {
            for _ in 0..count {
                let inner_type = read_u32(r)?;
                let inner_count = read_u64(r)?;
                skip_array(r, inner_type, inner_count)?;
            }
            Ok(())
        }
        other => match scalar_size(other) {
            Some(size) => skip_bytes(r, count.saturating_mul(size)),
            None => Err(Error::MalformedGguf(format!(
                "unknown array entry type {other}"
            ))),
        },
    }
}

fn scalar_size(value_type: u32) -> Option<u64> {
    match value_type {
        GGUF_TYPE_UINT8 | GGUF_TYPE_INT8 | GGUF_TYPE_BOOL => Some(1),
        GGUF_TYPE_UINT16 | GGUF_TYPE_INT16 => Some(2),
        GGUF_TYPE_UINT32 | GGUF_TYPE_INT32 | GGUF_TYPE_FLOAT32 => Some(4),
        GGUF_TYPE_UINT64 | GGUF_TYPE_INT64 | GGUF_TYPE_FLOAT64 => Some(8),
        _ => None,
    }
}

fn skip_bytes<R: Read>(r: &mut R, mut n: u64) -> Result<()> {
    let mut buf = [0u8; 8192];
    while n > 0 {
        let take = n.min(buf.len() as u64) as usize;
        r.read_exact(&mut buf[..take]).map_err(Error::IoError)?;
        n -= take as u64;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_shard_names_are_resolved() {
        let first = Path::new("/models/Foo-UD-IQ4_XS-00001-of-00003.gguf");
        assert_eq!(
            shard_path(first, 2),
            PathBuf::from("/models/Foo-UD-IQ4_XS-00002-of-00003.gguf")
        );
        assert_eq!(
            shard_path(first, 3),
            PathBuf::from("/models/Foo-UD-IQ4_XS-00003-of-00003.gguf")
        );
    }

    #[test]
    fn ordinary_names_are_left_alone() {
        let single = Path::new("/models/Kolibri-1-Q8_0.gguf");
        assert_eq!(shard_path(single, 2), single);

        let misleading = Path::new("/models/foo-2024-of-2025-model.gguf");
        assert_eq!(shard_path(misleading, 2), misleading);
    }

    #[test]
    fn non_gguf_is_rejected() {
        let path = std::env::temp_dir().join(format!("not-a-gguf-{}", std::process::id()));
        std::fs::write(&path, b"this is not a gguf file").unwrap();
        let error = GgufMeta::read(&path).unwrap_err();
        assert!(matches!(error, Error::NotAGgufFile(_)), "got {error:?}");
        let _ = std::fs::remove_file(&path);
    }
}
