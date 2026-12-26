//! `fffmpeg` — the command line transcoder.
use fffmpeg::cli::CommandLine;
use fffmpeg::pipeline::{self, Shared};
use fffmpeg::{log, registry, VERSION};
use fffmpeg_core::{MediaType, PixelFormat};
use std::process::ExitCode;
use std::sync::atomic::Ordering;
use std::sync::Arc;

// musl's allocator is slow under threads; see Cargo.toml.
#[cfg(target_env = "musl")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn banner() -> String {
    format!(
        "fffmpeg version {VERSION} — Fast, Forward, Fearless. Written in Rust.\n  {} formats, {} codecs, {} filters · {} CPU threads\n",
        registry().formats.len(),
        registry().codecs.len(),
        registry().filters.len(),
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    )
}

const HELP: &str = "\
Usage: fffmpeg [global options] {[input options] -i input}... {[output options] output}...

The command line is compatible with ffmpeg. Common options:

Global:
  -y / -n                 overwrite / never overwrite output files
  -hide_banner            do not print the banner
  -loglevel, -v LEVEL     quiet | error | warning | info | verbose | debug
  -stats / -nostats       print / hide encoding progress
  -progress URL           write machine readable progress to URL (- for stdout)
  -filter_complex GRAPH   complex filtergraph with labelled inputs/outputs
  -threads N              worker thread budget for codecs (0 = auto)
  -benchmark              print timing information at the end

Per file (place before the file they apply to):
  -f FMT                  force format
  -ss TIME / -t DUR / -to TIME   seek / duration / stop position
  -c[:spec] CODEC         codec (`copy` to stream copy); -c:v, -c:a, -c:s
  -map SPEC               select streams (0:v:0, 1:a, [label], -0:s, 0:a?)
  -vn / -an / -sn / -dn   disable video / audio / subtitles / data
  -b[:spec] RATE          bitrate (e.g. 2M, 128k)
  -q[:spec] Q             quality scale
  -vf / -af GRAPH         video / audio filter chain
  -r FPS, -s WxH, -pix_fmt FMT, -aspect A      video parameters
  -ar HZ, -ac N, -sample_fmt FMT              audio parameters
  -frames[:spec] N        stop after N frames
  -metadata[:s:spec] k=v  set metadata
  -shortest               finish when the shortest stream ends
  -stream_loop N, -re, -itsoffset T           input looping / realtime / offset
  Any other `-option value` is passed to the (de)muxer and codecs (crf, preset, g, movflags ...).

Network input (http://, https://, HLS playlists; before -i):
  -rw_timeout USEC        socket read / write timeout in microseconds (error when exceeded)
  -user_agent STR, -referer URL, -headers \"K: V\\r\\n...\", -cookies STR
  -reconnect 1            reconnect on read errors, including timeouts
  -reconnect_streamed 1   also for streams without range support
  -reconnect_delay_max S  give up when the back-off delay exceeds S seconds
  -seekable -1|0|1        range request seeking: auto / never / always
  -http_persistent 0|1    keep connections alive (default 1)
  -live_start_index N     HLS live: start N segments from the end (default -3)
  -max_reload N           HLS live: idle playlist reloads before giving up (default 3)
  -hls_variant N          HLS: play variant N of the master playlist (default: highest bandwidth)
  -fflags +discardcorrupt drop packets damaged by transport stream errors

Information:
  -version  -formats  -demuxers  -muxers  -codecs  -encoders  -decoders
  -filters  -pix_fmts  -sample_fmts  -protocols  -h

Examples:
  fffmpeg -i in.mov out.mp4
  fffmpeg -i in.mkv -c copy -ss 10 -t 30 clip.mp4
  fffmpeg -i in.mp4 -vf scale=1280:-2 -c:v h264 -b:v 2M -c:a aac -b:a 128k out.mp4
  fffmpeg -f lavfi -i testsrc=d=5:s=1280x720:r=30 -f lavfi -i sine=f=440:d=5 out.mkv
  fffmpeg -i in.wav -af loudnorm,aresample=48000 out.flac
";

fn list(cl: &CommandLine) -> Option<String> {
    use std::fmt::Write;
    let reg = registry();
    let mut s = String::new();
    if cl.global_flag("version") {
        return Some(banner());
    }
    if cl.global_flag("h") || cl.global_flag("help") || cl.global_flag("?") {
        return Some(format!("{}{}", banner(), HELP));
    }
    if cl.global_flag("formats") || cl.global_flag("demuxers") || cl.global_flag("muxers") {
        let only_d = cl.global_flag("demuxers");
        let only_m = cl.global_flag("muxers");
        s.push_str("File formats:\n D. = Demuxing supported\n .E = Muxing supported\n --\n");
        let mut f: Vec<_> = reg.formats.iter().collect();
        f.sort_by_key(|f| f.name);
        for d in f {
            if (only_d && d.demuxer.is_none()) || (only_m && d.muxer.is_none()) {
                continue;
            }
            let _ = writeln!(
                s,
                " {}{} {:<16} {}",
                if d.demuxer.is_some() { 'D' } else { ' ' },
                if d.muxer.is_some() { 'E' } else { ' ' },
                d.name,
                d.long_name
            );
        }
        return Some(s);
    }
    if cl.global_flag("codecs") || cl.global_flag("encoders") || cl.global_flag("decoders") {
        let only_e = cl.global_flag("encoders");
        let only_d = cl.global_flag("decoders");
        s.push_str("Codecs:\n D..... = Decoding supported\n .E.... = Encoding supported\n ..V/A/S = Video / Audio / Subtitle\n ...I.. = Intra frame-only codec\n ....L. = Lossless\n ------\n");
        let mut c: Vec<_> = reg.codecs.iter().collect();
        c.sort_by_key(|c| (c.id.media_type().name(), c.id.name(), -c.priority));
        for d in c {
            if (only_e && d.encoder.is_none()) || (only_d && d.decoder.is_none()) {
                continue;
            }
            let m = match d.id.media_type() {
                MediaType::Video => 'V',
                MediaType::Audio => 'A',
                MediaType::Subtitle => 'S',
                _ => 'D',
            };
            let name = if d.name == d.id.name() { d.name.to_string() } else { format!("{} ({})", d.name, d.id.name()) };
            let _ = writeln!(
                s,
                " {}{}{}{}{} {:<28} {}",
                if d.decoder.is_some() { 'D' } else { '.' },
                if d.encoder.is_some() { 'E' } else { '.' },
                m,
                if d.id.is_intra_only() { 'I' } else { '.' },
                if d.id.is_lossless() { 'L' } else { '.' },
                name,
                d.long_name
            );
        }
        return Some(s);
    }
    if cl.global_flag("protocols") {
        let mut input = vec!["file", "pipe"];
        input.extend(fffmpeg_core::io::registered_protocols());
        input.sort_unstable();
        s.push_str("Supported file protocols:\nInput:\n");
        for p in input {
            let _ = writeln!(s, "  {p}");
        }
        let mut output = vec!["file", "pipe"];
        output.extend(fffmpeg_core::io::registered_output_protocols());
        output.sort_unstable();
        s.push_str("Output:\n");
        for p in output {
            let _ = writeln!(s, "  {p}");
        }
        return Some(s);
    }
    if cl.global_flag("filters") {
        s.push_str("Filters:\n");
        let mut f: Vec<_> = reg.filters.iter().collect();
        f.sort_by_key(|f| f.name);
        for d in f {
            let _ = writeln!(s, " {:<20} {:<8} {}", d.name, d.signature, d.description);
        }
        return Some(s);
    }
    if cl.global_flag("pix_fmts") {
        s.push_str("Pixel formats:\nname            planes components depth bits/pixel\n");
        for f in PixelFormat::ALL {
            let d = f.desc();
            let _ = writeln!(s, "{:<16} {:>5} {:>10} {:>5} {:>10}", d.name, d.planes, d.components, d.depth, d.bpp);
        }
        return Some(s);
    }
    if cl.global_flag("sample_fmts") {
        s.push_str("name   depth\nu8        8\ns16      16\ns32      32\nflt      32\ndbl      64\n");
        return Some(s);
    }
    None
}

/// Keep large blocks in the allocator instead of handing them back to the system.
///
/// Decoded frames are megabytes each, are allocated by the decoder thread and freed by
/// the thread that consumes them. With glibc's defaults the free end of the heap is
/// returned to the kernel whenever it grows past a few frames, and the next frame takes
/// page faults for memory the process had a moment ago (measured on a 1080p decode:
/// several percent of the run in page faults and unmapping, in some runs and not in
/// others). Both thresholds are fixed here, which also stops glibc from adapting them:
/// blocks up to 32 MiB come from the heap, and the heap is only trimmed when 256 MiB at
/// its end are free. Settings given in the environment (`MALLOC_..._`) are left alone.
#[cfg(all(target_os = "linux", target_env = "gnu", target_pointer_width = "64"))]
fn tune_allocator() {
    use std::ffi::c_int;
    // From glibc's <malloc.h>.
    const M_TRIM_THRESHOLD: c_int = -1;
    const M_MMAP_THRESHOLD: c_int = -3;
    extern "C" {
        fn mallopt(param: c_int, value: c_int) -> c_int;
    }
    if ["MALLOC_TRIM_THRESHOLD_", "MALLOC_MMAP_THRESHOLD_"].iter().any(|v| std::env::var_os(v).is_some()) {
        return;
    }
    // SAFETY: `mallopt` only stores the two limits; it is called before any other
    // thread exists, and a value it does not accept is ignored (it returns 0).
    unsafe {
        mallopt(M_MMAP_THRESHOLD, 32 << 20);
        mallopt(M_TRIM_THRESHOLD, 256 << 20);
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu", target_pointer_width = "64")))]
fn tune_allocator() {}

fn main() -> ExitCode {
    tune_allocator();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cl = match CommandLine::parse(&args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("fffmpeg: {e}");
            return ExitCode::from(1);
        }
    };
    if let Some(l) = cl.global("loglevel") {
        match log::parse_level(l) {
            Some(v) => log::set_level(v),
            None => {
                eprintln!("fffmpeg: invalid loglevel '{l}'");
                return ExitCode::from(1);
            }
        }
    }
    if let Some(text) = list(&cl) {
        print!("{text}");
        return ExitCode::SUCCESS;
    }
    if !cl.global_flag("hide_banner") && log::enabled(log::INFO) {
        eprint!("{}", banner());
    }
    if cl.inputs.is_empty() && cl.outputs.is_empty() && cl.globals("filter_complex").is_empty() {
        eprint!("{HELP}");
        eprintln!("\nUse -h for help. At least one output file must be specified.");
        return ExitCode::from(1);
    }
    let shared = Arc::new(Shared::default());
    {
        let s = shared.clone();
        let _ = ctrlc::set_handler(move || {
            if s.stop.swap(true, Ordering::SeqCst) {
                // second Ctrl-C: give up immediately
                std::process::exit(130);
            }
            eprintln!("\nStopping: finishing the output files (press Ctrl-C again to abort)...");
        });
    }
    let cpu_start = std::time::Instant::now();
    match pipeline::run(&cl, registry(), shared) {
        Ok(sum) => {
            if cl.global_flag("benchmark") {
                let secs = sum.elapsed.as_secs_f64();
                eprintln!(
                    "bench: rtime={:.3}s frames={} fps={:.1} speed={:.2}x",
                    secs,
                    sum.frames,
                    sum.frames as f64 / secs.max(1e-9),
                    sum.out_time_us as f64 / 1e6 / secs.max(1e-9)
                );
            }
            let _ = cpu_start;
            if sum.decode_errors > 0 {
                fffmpeg::log_warn!("{} packets could not be decoded", sum.decode_errors);
            }
            ExitCode::SUCCESS
        }
        Err(e) => {
            fffmpeg::log_error!("fffmpeg: {e}");
            ExitCode::from(1)
        }
    }
}
