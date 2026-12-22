//! Cross-platform static link script for vendor/kissat-hybrid (macOS/Linux/Windows).

use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let build_dir = manifest_dir
        .join("..")
        .join("vendor")
        .join("kissat-hybrid")
        .join("build");
    let lib_name = if cfg!(target_env = "msvc") && build_dir.join("kissat.lib").is_file() {
        "kissat.lib"
    } else {
        "libkissat.a"
    };
    let lib_src = build_dir.join(lib_name);
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let lib_dst = out_dir.join(lib_name);
    fs::copy(&lib_src, &lib_dst)
        .unwrap_or_else(|e| panic!("failed to copy {}: {}", lib_src.display(), e));
    println!("cargo:rerun-if-changed={}", lib_src.display());
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=kissat");
}
