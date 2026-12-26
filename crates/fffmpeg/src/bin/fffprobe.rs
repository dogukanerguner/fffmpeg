//! `fffprobe` — media stream analyzer with an ffprobe-compatible command line.
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let status = fffmpeg::probe::run::main(&args);
    fffmpeg::probe::open::cleanup();
    ExitCode::from(status)
}
