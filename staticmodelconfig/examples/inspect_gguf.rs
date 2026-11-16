//! Prints the metadata derived from a GGUF header.
//!
//! This is the read-only replacement for `update_static_config_files` as far as metadata is
//! concerned: nothing is fetched from a running server and nothing is written back into a config
//! file. `AgentConfiguration` derives the same values at load time.
//!
//! Usage:
//!   cargo run -p staticmodelconfig --example inspect_gguf -- <model.gguf> [more.gguf ...]

use staticmodelconfig::GgufMeta;
use std::path::Path;

fn main() {
    let paths: Vec<String> = std::env::args().skip(1).collect();
    if paths.is_empty() {
        eprintln!("usage: inspect_gguf <model.gguf> [more.gguf ...]");
        std::process::exit(2);
    }

    for path in paths {
        match GgufMeta::read(Path::new(&path)) {
            Ok(meta) => {
                println!("{path}");
                println!("  arch       {}", meta.arch);
                println!("  layers     {}", meta.n_layer);
                println!("  n_ctx_train {}", meta.n_ctx_train);
                println!("  n_embd     {}", meta.n_embd);
                println!("  n_vocab    {}", meta.n_vocab);
                println!(
                    "  n_params   {} ({:.1} B)",
                    meta.n_params,
                    meta.n_params as f64 / 1e9
                );
                println!(
                    "  size       {} bytes ({:.1} GB across {} shard(s))",
                    meta.size,
                    meta.size as f64 / 1e9,
                    meta.split_count
                );
            }
            Err(error) => eprintln!("{path}: {error}"),
        }
    }
}
