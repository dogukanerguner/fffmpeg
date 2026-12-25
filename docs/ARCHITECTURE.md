# FFFmpeg architecture & conventions

FFFmpeg is a Cargo workspace. `fffmpeg-core` defines the data model and the plug-in
traits; every other crate implements formats / codecs / filters against those traits
and exposes a single entry point:

```rust
pub fn register(reg: &mut fffmpeg_core::Registry)
```

The `fffmpeg` crate (CLI + pipeline engine) calls every `register` and drives the
demux → decode → filter → encode → mux pipeline.

Read these files in `crates/fffmpeg-core/src/` before writing code — they are short and
are the contract:

| file | contents |
|---|---|
| `traits.rs` | `Demuxer`, `Muxer`, `Decoder`, `Encoder`, `Filter`, `EncoderConfig`, `LinkInfo` |
| `registry.rs` | `Registry`, `FormatDesc`, `CodecDesc`, `FilterDesc`, probing |
| `packet.rs` | `Packet`, `CodecParameters`, `Stream` |
| `frame.rs` | `VideoFrame`, `AudioFrame`, `Frame`, `Plane` |
| `pixfmt.rs` / `pixconv.rs` | pixel formats, layout helpers, format conversion |
| `sample.rs` | `SampleFormat`, `AudioData` (always planar), interleave helpers |
| `io.rs` | `Input` (buffered reader, peek/seek/skip, `read_u32be`...), `Output` |
| `bits.rs` | `BitReader`/`BitWriter` (MSB first), `BitReaderLe`/`BitWriterLe` |
| `rational.rs` | `Rational`, `rescale`, `parse_time` |
| `options.rs` | `Options` (ordered string dictionary, also used as `Metadata`) |
| `expr.rs` | ffmpeg-compatible expression evaluator |
| `h26x.rs` | Annex B ⇄ length-prefixed NALs, avcC, SPS parsing, AAC ASC helpers |
| `codec_id.rs` | `CodecId`, `MediaType` |

## Hard rules

1. **Never panic on malformed input.** Every size / index read from a file must be
   validated; return `Error::InvalidData`. No unbounded allocations from untrusted
   sizes (cap or use `Input::read_vec`, which checks against the file size).
2. **No `unsafe`** unless there is no alternative (FFI). Never for speed alone.
3. **Clean-room.** Implement from the public specifications. Do not copy code from
   FFmpeg or any (L)GPL project.
4. Pure-Rust dependencies only, and only when really needed (state them in your
   report). Each crate must compile with `cargo build -p <crate>` on stable Rust.
5. Do not edit `fffmpeg-core` or other crates. If the core lacks something, work
   around it locally and say so in your final report.
6. Every implementation needs unit tests. Round-trip tests (encode → decode,
   mux → demux) are mandatory. Interop tests against the system `ffmpeg`/`ffprobe`
   binaries are strongly encouraged; they must *skip* (not fail) when the binary is
   missing (`which ffmpeg`). Put temporary files under `std::env::temp_dir()` in a
   unique sub-directory and clean up.
7. Zero compiler warnings in your crate.
8. Performance matters: avoid per-sample/per-pixel allocation, bounds-check-heavy
   inner loops and needless copies; use `rayon` (workspace dependency) where data
   parallelism is natural (rows, planes, independent frames).

## Timestamp conventions

* `Stream::time_base` is the unit of packet timestamps of that stream.
* Demuxers set `packet.time_base = stream.time_base`, `packet.stream_index`,
  `pts`, `dts` (when known), `duration` (when known) and `key`.
* Decoders copy the packet's `pts`/`time_base` to the frame (`VideoFrame::duration`
  from the packet duration). Audio decoders whose packets lack a pts continue from
  the previous frame (`pts + samples` rescaled).
* Encoders emit packets in `EncoderConfig::time_base`. Incoming frames carry their
  own `time_base`; rescale with `fffmpeg_core::rescale`. Audio encoders derive pts
  from a running sample counter anchored at the first frame's pts.
* Muxers choose their own stream time base and rescale every packet from
  `packet.time_base` (never assume it equals anything).
* Demuxer `seek(ts_us)` takes microseconds and must land on a keyframe at or before
  the target when the container has an index.

## Payload conventions (must match across crates)

| codec | packet payload | `extradata` |
|---|---|---|
| `rawvideo` | tightly packed planes (`VideoFrame::to_packed_bytes`) | – |
| `pcm_*` | interleaved samples in the codec's byte order | – |
| `h264`, `hevc` | if `extradata[0] == 1`: length-prefixed NALs (MP4 form), else Annex B | avcC / hvcC record, or Annex B parameter sets, or empty |
| `aac` | raw AAC frames (no ADTS header) | AudioSpecificConfig |
| `mp3` | one MPEG audio frame per packet (with its 4 byte header) | – |
| `flac` | one FLAC frame per packet | the 34 byte STREAMINFO block body |
| `vorbis`, `theora` | one codec packet | Xiph-laced headers (Matroska `CodecPrivate` layout: `0x02, len(id), len(comment), id, comment, setup`) |
| `opus` | one Opus packet | `OpusHead` (starts with the 8 bytes `OpusHead`) |
| `alac` | one ALAC frame | 36 byte magic cookie (`00 00 00 24 'alac' 00 00 00 00` + 24 byte config) |
| `av1` | one temporal unit of OBUs (low-overhead format, no temporal delimiter required) | `av1C` record (starts `0x81`) or empty |
| `vp8`, `vp9` | one frame | – |
| `mjpeg`, `png`, `bmp`, `gif`, ... | one complete image file per packet | – |
| `subrip`, `webvtt`, `text` | UTF-8 cue text only (no index / timing lines); timing in `pts`/`duration` | – |
| `ass` | Matroska form: `ReadOrder,Layer,Style,Name,MarginL,MarginR,MarginV,Effect,Text` | the `[Script Info]` + `[V4+ Styles]` + `[Events]`/`Format:` header text |
| `mov_text` | 16-bit BE length + UTF-8 text (+ optional style boxes) | – |

Audio frames are always planar (`AudioData`): 24-bit audio is stored in `S32`,
left-justified, with `CodecParameters::bits_per_sample = 24`.

Video frames: `Plane::stride` may be larger than the visible row. Use
`PixelFormat::plane_width/plane_height/plane_row_bytes`. JPEG-style full range YUV
is `Yuv420p` etc. with `ColorInfo.range == ColorRange::Full`.

## Registering

```rust
pub fn register(reg: &mut Registry) {
    reg.add_format(FormatDesc {
        extensions: &["wav"],
        probe: Some(wav::probe),
        demuxer: Some(wav::open),
        muxer: Some(wav::create),
        default_audio: CodecId::PcmS16le,
        ..FormatDesc::new("wav", "WAV / WAVE (Waveform Audio)")
    });
    reg.add_codec(CodecDesc {
        decoder: Some(pcm::make_decoder),
        encoder: Some(pcm::make_encoder),
        sample_fmts: &[SampleFormat::S16],
        ..CodecDesc::new(CodecId::PcmS16le, "pcm_s16le", "PCM signed 16-bit little-endian")
    });
}
```

Use the same short names as ffmpeg (`-f` names, codec names, filter names and filter
option names) so existing command lines keep working.

## Filters

* Audio on links is `SampleFormat::F32`, except that graph outputs and filters that opt in
  (`takes_any_sample_format`: `aresample`, `aformat`, `pan`, `anull`) keep the incoming format; the pipeline tells the graph the encoder's sample format (`Graph::set_output_sample_format`) and `loudnorm` emits F64; video arrives in one of
  `accepted_pix_fmts` (the graph inserts conversions).
* Options arrive as an `Options` dictionary; positional arguments are mapped to the
  names listed in `FilterDesc::positional`.
* Frames carry their own `pts`/`time_base`.
* Multi-input filters buffer internally and must cope with inputs ending at
  different times (`input_eof`).
