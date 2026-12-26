//! `fffprobe` — media stream analyzer with an ffprobe-compatible command line.
use fffmpeg::pipeline::open_demuxer;
use fffmpeg::probe::{self, Entries, Section, Writer};
use fffmpeg::{log, registry, VERSION};
use fffmpeg_core::{Error, Options};
use std::process::ExitCode;

// musl's allocator is slow under threads; see Cargo.toml.
#[cfg(target_env = "musl")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

const HELP: &str = "\
Usage: fffprobe [options] input

  -show_format            show container information
  -show_streams           show stream information
  -show_packets           show every packet
  -show_chapters          show chapters
  -count_packets          count packets per stream (adds nb_read_packets)
  -show_entries LIST      e.g. format=duration:stream=codec_name,width,height:stream_tags=language
  -select_streams SPEC    e.g. v:0, a, 1
  -of, -print_format W    default | json | csv | flat | compact (default=nw=1:nk=1, csv=p=0)
  -f FMT                  force input format
  -v, -loglevel LEVEL     quiet | error | info ...
  -hide_banner
";

fn run() -> Result<(), Error> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut url: Option<String> = None;
    let mut show_format = false;
    let mut show_streams = false;
    let mut show_packets = false;
    let mut show_chapters = false;
    let mut count_packets = false;
    let mut entries: Option<Entries> = None;
    let mut select: Option<String> = None;
    let mut writer = Writer::parse("default");
    let mut format: Option<String> = None;
    let mut options = Options::new();
    let mut hide_banner = false;
    let mut i = 0;
    let need = |i: &mut usize, name: &str| -> Result<String, Error> {
        *i += 1;
        args.get(*i - 1).cloned().ok_or_else(|| Error::arg(format!("missing argument for option '{name}'")))
    };
    while i < args.len() {
        let a = args[i].clone();
        i += 1;
        if !a.starts_with('-') || a == "-" {
            url = Some(a);
            continue;
        }
        let name = a.trim_start_matches('-');
        match name {
            "show_format" => show_format = true,
            "show_streams" => show_streams = true,
            "show_packets" => show_packets = true,
            "show_chapters" => show_chapters = true,
            "count_packets" => count_packets = true,
            "show_error" | "show_programs" | "show_frames" | "pretty" | "unit" | "prefix" | "sexagesimal"
            | "byte_binary_prefix" | "show_private_data" | "private" | "show_data" | "show_data_hash" | "bitexact"
            | "count_frames" | "find_stream_info" => {
                if name == "show_data_hash" {
                    i += 1;
                }
            }
            "hide_banner" => hide_banner = true,
            "h" | "help" | "?" => {
                print!("fffprobe version {VERSION}\n{HELP}");
                return Ok(());
            }
            "version" => {
                println!("fffprobe version {VERSION}");
                return Ok(());
            }
            "show_entries" => entries = Some(Entries::parse(&need(&mut i, name)?)),
            "select_streams" => select = Some(need(&mut i, name)?),
            "of" | "print_format" | "output_format" => writer = Writer::parse(&need(&mut i, name)?),
            "f" => format = Some(need(&mut i, name)?),
            "i" => url = Some(need(&mut i, name)?),
            "v" | "loglevel" => {
                let l = need(&mut i, name)?;
                log::set_level(log::parse_level(&l).ok_or_else(|| Error::arg(format!("invalid loglevel '{l}'")))?);
            }
            other => {
                let v = need(&mut i, other)?;
                options.set(other, v);
            }
        }
    }
    let Some(url) = url else {
        eprint!("fffprobe version {VERSION}\n{HELP}");
        return Err(Error::arg("You have to specify one input file."));
    };
    for (short, long) in [
        ("r", "framerate"),
        ("s", "video_size"),
        ("pix_fmt", "pixel_format"),
        ("ar", "sample_rate"),
        ("ac", "channels"),
    ] {
        if let Some(v) = options.get(short).map(str::to_string) {
            options.set(long, v);
        }
    }
    let (desc, mut demuxer) = open_demuxer(registry(), &url, format.as_deref(), &options)?;
    let _ = hide_banner;
    if log::enabled(log::INFO) {
        eprint!("{}", probe::dump_input(0, &url, desc, demuxer.as_ref()));
    }
    if let Some(e) = &entries {
        show_format |= e.has("format");
        show_streams |= e.has("stream");
        show_packets |= e.has("packet");
        show_chapters |= e.has("chapter");
    }
    let streams = probe::refined_streams(&url, desc, demuxer.as_ref());
    let mut sections: Vec<Section> = Vec::new();
    let mut counts = vec![0u64; streams.len()];
    if show_packets || count_packets {
        loop {
            match demuxer.read_packet() {
                Ok(p) => {
                    let si = p.stream_index;
                    if si >= streams.len() || !probe::stream_selected(select.as_deref(), &streams, si) {
                        continue;
                    }
                    counts[si] += 1;
                    if show_packets {
                        sections.push(probe::filter_section(
                            probe::packet_section(&p, streams[si].media_type()),
                            entries.as_ref(),
                        ));
                    }
                }
                Err(Error::Eof) => break,
                Err(Error::Again) => continue,
                Err(e) => return Err(e),
            }
        }
    }
    if show_streams {
        for (i, s) in streams.iter().enumerate() {
            if !probe::stream_selected(select.as_deref(), &streams, i) {
                continue;
            }
            let mut sec = probe::stream_section(s);
            if count_packets {
                sec.fields.push(("nb_read_packets", probe::Val::S(counts[i].to_string())));
            }
            sections.push(probe::filter_section(sec, entries.as_ref()));
        }
    }
    if show_chapters {
        for (i, c) in demuxer.chapters().iter().enumerate() {
            let mut sec = Section { name: "chapter", ..Default::default() };
            sec.fields.push(("id", probe::Val::I(i as i64)));
            sec.fields.push(("time_base", probe::Val::S("1/1000000".into())));
            sec.fields.push(("start", probe::Val::I(c.start_us)));
            sec.fields.push(("start_time", probe::Val::S(format!("{:.6}", c.start_us as f64 / 1e6))));
            sec.fields.push(("end", probe::Val::I(c.end_us)));
            sec.fields.push(("end_time", probe::Val::S(format!("{:.6}", c.end_us as f64 / 1e6))));
            if !c.title.is_empty() {
                sec.tags.push(("title".into(), c.title.clone()));
            }
            sections.push(probe::filter_section(sec, entries.as_ref()));
        }
    }
    if show_format {
        sections.push(probe::filter_section(probe::format_section(&url, desc, demuxer.as_ref()), entries.as_ref()));
    }
    if !sections.is_empty() || writer.kind == "json" {
        print!("{}", probe::render(&sections, &writer));
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("fffprobe: {e}");
            ExitCode::from(1)
        }
    }
}
