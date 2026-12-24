//! Network input for FFFmpeg.
//!
//! * `http://` / `https://` input: a seekable reader built on HTTP range requests with
//!   keep-alive, redirects, timeouts and reconnection (feature `http`).
//! * The HLS demuxer: master and media playlists, MPEG-TS / fragmented MP4 / packed audio
//!   segments, AES-128, byte ranges, discontinuities, alternate audio renditions and live
//!   playlists, for both local files and HTTP.
pub mod hls;
#[cfg(feature = "http")]
pub mod http;
pub mod log;
pub mod source;
#[cfg(feature = "http")]
mod transport;
pub mod url;

/// Register the `http` and `https` protocols with [`fffmpeg_core::Input::open`].
/// Without the `http` feature this does nothing.
pub fn register_protocols() {
    #[cfg(feature = "http")]
    {
        fffmpeg_core::io::register_protocol("http", http::open_input);
        fffmpeg_core::io::register_protocol("https", http::open_input);
    }
}

/// Option names understood by the protocol layer and the HLS demuxer (for `-h` listings and
/// for front ends that want to tell protocol options from codec options).
pub const OPTION_NAMES: &[&str] = &[
    "rw_timeout",
    "timeout",
    "user_agent",
    "headers",
    "referer",
    "cookies",
    "reconnect",
    "reconnect_streamed",
    "reconnect_at_eof",
    "reconnect_on_network_error",
    "reconnect_delay_max",
    "reconnect_max_retries",
    "http_persistent",
    "http_proxy",
    "seekable",
    "multiple_requests",
    "live_start_index",
    "max_reload",
    "m3u8_hold_counters",
    "seg_max_retry",
    "allowed_extensions",
    "allowed_segment_extensions",
    "extension_picky",
    "protocol_whitelist",
    "http_seekable",
    "hls_variant",
];
