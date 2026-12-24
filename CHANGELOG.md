# Changelog

## 0.1.0 — unreleased

First public version.

### Engine
- `fffmpeg` and `fffprobe` binaries with an ffmpeg / ffprobe compatible command line.
- Threaded pipeline: demux, decode, filter graph, encode and mux each run on their own thread.
- Filter graphs in ffmpeg syntax (simple chains and labelled complex graphs) with automatic
  pixel format and sample format conversion between filters.
- Stream copy, accurate and keyframe seeking, `-map`, metadata / chapter / disposition handling.
- `lavfi` virtual inputs and `concat` lists.
- Extensions: `-plan` (dry run), `-chunks` (chunk-parallel encoding), order-preserving
  parallel decoding for codecs with independent packets.

### Performance
- NEON kernels for the JPEG DCT and quantiser, PNG filters, the polyphase scaler and the
  pixel format converter, with scalar fallbacks that give identical output.
- Chunk-parallel MP3 and AAC decoding, GOP-parallel software H.264 decoding.
- AV1 encoding through SVT-AV1 when the library is installed (rav1e otherwise).
- Audio frames are merged into larger blocks between decoder and filters; raw video packets
  move through the pipeline without being copied; the muxer wakes as soon as work arrives.
- GIF encoding runs in parallel and takes a `-colors` option.

### Containers
- MP4 / MOV (progressive, faststart, fragmented), Matroska / WebM, MPEG-TS, HLS, AVI, FLV, IVF,
  Ogg, WAV / RF64 / W64, AIFF, AU, CAF, FLAC, MP3, ADTS, AC-3 / E-AC-3, raw H.264 / HEVC / AV1,
  image sequences, GIF, APNG, YUV4MPEG, raw video, SRT / WebVTT / ASS.

### Codecs
- Native: FLAC, AAC-LC, PCM family, G.711, ADPCM (IMA WAV, MS), JPEG / MJPEG, PNG, APNG, GIF,
  BMP, PNM, QOI, TGA, TIFF.
- Bridged: MP3, Vorbis, Opus, ALAC, AV1, WebP (Rust libraries); H.264 via OpenH264 (C++);
  H.264 / HEVC / ProRes / AAC via Apple VideoToolbox and AudioToolbox on macOS.

### Filters
- About 175 video filters, audio filters and sources.

See the "Known limitations" section of the README for what is not there yet.
