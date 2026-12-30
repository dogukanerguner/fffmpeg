//! Network input and output for FFFmpeg.
//!
//! * `http://` / `https://` input: a seekable reader built on HTTP range requests with
//!   keep-alive, redirects, timeouts and reconnection (feature `http`).
//! * `http://` / `https://` output: an upload (`PUT`, `POST`), of one file or of the playlists
//!   and segments of the HLS muxer.
//! * A server for a live HLS output, which Low-Latency HLS needs (feature `http`).
//! * `tcp://` and `unix://` input and output: plain byte streams over a socket, connecting
//!   or listening (feature `sockets`).
//! * `udp://` input and output: a stream in datagrams, unicast or multicast (feature `sockets`).
//! * `srt://` input and output: the live mode of SRT, calling or listening (feature `sockets`).
//! * `rtmp://` and `rtmps://`: publishing, playing, and listening for one peer (feature
//!   `sockets`; TLS needs `http`).
//! * WHIP output: a live stream over WebRTC (features `http` and `sockets` together).
//! * The HLS demuxer: master and media playlists, MPEG-TS / fragmented MP4 / packed audio
//!   segments, AES-128, byte ranges, discontinuities, alternate audio renditions and live
//!   playlists, for both local files and HTTP.
pub mod hls;
#[cfg(feature = "http")]
pub mod http;
#[cfg(feature = "sockets")]
pub mod icecast;
#[cfg(feature = "sockets")]
mod link;
pub mod log;
#[cfg(feature = "sockets")]
mod md5;
#[cfg(feature = "sockets")]
pub mod rtmp;
#[cfg(feature = "sockets")]
pub mod rtsp;
#[cfg(feature = "http")]
pub mod serve;
#[cfg(feature = "sockets")]
mod sha256;
#[cfg(feature = "sockets")]
pub mod socket;
pub mod source;
#[cfg(feature = "sockets")]
pub mod srt;
#[cfg(feature = "http")]
mod tls;
#[cfg(feature = "http")]
mod transport;
#[cfg(feature = "sockets")]
pub mod udp;
pub mod url;
#[cfg(all(feature = "http", feature = "sockets"))]
pub mod whip;

#[cfg(any(feature = "http", feature = "sockets"))]
fn base64(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for c in data.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        out.push(T[(n >> 18) as usize & 63] as char);
        out.push(T[(n >> 12) as usize & 63] as char);
        out.push(if c.len() > 1 { T[(n >> 6) as usize & 63] as char } else { '=' });
        out.push(if c.len() > 2 { T[n as usize & 63] as char } else { '=' });
    }
    out
}

#[cfg(feature = "sockets")]
/// Errors of this crate as I/O errors, for the inside of a reader or writer.
fn to_io(e: fffmpeg_core::Error) -> std::io::Error {
    use fffmpeg_core::Error;
    use std::io;
    match e {
        Error::Io(e) => e,
        Error::InvalidArgument(m) => io::Error::new(io::ErrorKind::InvalidInput, m),
        e => io::Error::other(e.to_string()),
    }
}

/// Register the `http` and `https` protocols with [`fffmpeg_core::Input::open`] (feature
/// `http`), and `tcp`, `unix`, `udp`, `srt`, `rtmp` and `rtmps` for both input and output (feature `sockets`).
pub fn register_protocols() {
    #[cfg(feature = "http")]
    {
        fffmpeg_core::io::register_protocol("http", http::open_input);
        fffmpeg_core::io::register_protocol("https", http::open_input);
        fffmpeg_core::io::register_output_protocol("http", http::open_output);
        fffmpeg_core::io::register_output_protocol("https", http::open_output);
    }
    #[cfg(feature = "sockets")]
    {
        use fffmpeg_core::io::{register_output_protocol, register_protocol};
        register_protocol("tcp", socket::open_tcp_input);
        register_output_protocol("tcp", socket::open_tcp_output);
        // Registered everywhere, so that Windows answers "not supported" and not "no such file".
        register_protocol("unix", socket::open_unix_input);
        register_output_protocol("unix", socket::open_unix_output);
        register_protocol("udp", udp::open_input);
        register_output_protocol("udp", udp::open_output);
        register_output_protocol("icecast", icecast::open_output);
        // (an address for `-f rtp`, not a place for bytes)
        register_output_protocol("rtp", rtsp::refuse_output);
        register_output_protocol("srtp", rtsp::refuse_output);
        register_protocol("srt", srt::open_input);
        register_output_protocol("srt", srt::open_output);
        register_protocol("rtmp", rtmp::open_input);
        register_output_protocol("rtmp", rtmp::open_output);
        // (says so when the build has no TLS)
        register_protocol("rtmps", rtmp::open_input);
        register_output_protocol("rtmps", rtmp::open_output);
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
    "method",
    "ignore_io_errors",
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
    "listen",
    "listen_timeout",
    "recv_buffer_size",
    "send_buffer_size",
    "tcp_nodelay",
    "local_addr",
    "local_port",
    "localaddr",
    "localport",
    "pkt_size",
    "buffer_size",
    "fifo_size",
    "overrun_nonfatal",
    "reuse",
    "ttl",
    "broadcast",
    "mode",
    "passphrase",
    "pbkeylen",
    "enforced_encryption",
    "streamid",
    "srt_streamid",
    "latency",
    "rcvlatency",
    "peerlatency",
    "connect_timeout",
    "payload_size",
    "mss",
    "ffs",
    "rcvbuf",
    "sndbuf",
    "maxbw",
    "inputbw",
    "oheadbw",
    "tlpktdrop",
    "snddropdelay",
    "nakreport",
    "linger",
    "kmrefreshrate",
    "kmpreannounce",
    "minversion",
    "iptos",
    "ipttl",
    "transtype",
    "smoother",
    "messageapi",
    "tsbpd",
    "lossmaxttl",
    "cryptomode",
    "ipv6only",
    "max_callers",
    "rtmp_app",
    "rtmp_buffer",
    "rtmp_conn",
    "rtmp_enhanced_codecs",
    "rtmp_flashver",
    "rtmp_flush_interval",
    "rtmp_listen",
    "rtmp_live",
    "rtmp_pageurl",
    "rtmp_playpath",
    "rtmp_subscribe",
    "rtmp_swfurl",
    "rtmp_tcurl",
    "tls_verify",
    "rtsp_transport",
    "rtsp_flags",
    "max_delay",
    "reorder_queue_size",
    "min_port",
    "max_port",
    "stimeout",
    "content_type",
    "password",
    "ice_name",
    "ice_description",
    "ice_genre",
    "ice_url",
    "ice_public",
    "legacy_icecast",
    "tls",
    "allowed_media_types",
    "rtpflags",
    "payload_type",
    "ssrc",
    "rtp_timestamp",
    "seq",
    "cname",
    "rtcp_port",
    "srtp_out_suite",
    "srtp_out_params",
    "srtp_in_suite",
    "srtp_in_params",
    "multicast_address",
    "local_rtpport",
    "local_rtcpport",
    "sdp_flags",
    "rtp_flags",
    "verify",
    "ca_file",
    "cafile",
    "cert_file",
    "cert",
    "key_file",
    "key",
];
