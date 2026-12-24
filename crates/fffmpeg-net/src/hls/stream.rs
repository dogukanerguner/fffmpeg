//! The byte stream behind one media playlist: its segments, one after the other, fetched,
//! decrypted and (for live playlists) discovered by reloading the playlist.
use super::crypto::{sequence_iv, AesCbcReader};
use super::playlist::{self, Key, Map, MediaPlaylist, Playlist, Segment};
use crate::log::{verbose, warning};
use crate::source::{ByteStream, Loader};
use std::collections::HashMap;
use std::io::{self, Read};
use std::sync::Arc;
use std::time::{Duration, Instant};

const MAX_PLAYLIST: usize = 16 << 20;
const MAX_INIT: usize = 64 << 20;

/// Demuxer level HLS options (ffmpeg names).
#[derive(Clone, Debug)]
pub struct HlsOptions {
    /// Segment to start a live stream at: negative counts from the end (default -3).
    pub live_start_index: i64,
    /// Reloads of a live playlist without new segments before the stream is considered over.
    pub max_reload: u32,
    /// Extra attempts for a segment that fails to open.
    pub seg_max_retry: u32,
}

impl Default for HlsOptions {
    fn default() -> Self {
        HlsOptions { live_start_index: -3, max_reload: 3, seg_max_retry: 0 }
    }
}

/// Load and parse a playlist. Returns it with the URL it was finally served from.
pub fn load_playlist(loader: &Loader, url: &str) -> io::Result<(Playlist, String)> {
    let (data, final_url) = loader.read_all(url, MAX_PLAYLIST)?;
    let text = String::from_utf8_lossy(&data);
    let pl = playlist::parse(&text, &final_url)
        .map_err(|m| io::Error::new(io::ErrorKind::InvalidData, format!("{url}: {m}")))?;
    Ok((pl, final_url))
}

/// The media sequence number a new reader starts at.
pub fn start_sequence(pl: &MediaPlaylist, o: &HlsOptions) -> u64 {
    let n = pl.segments.len() as i64;
    if pl.endlist || n == 0 {
        return pl.media_sequence;
    }
    let idx = if o.live_start_index < 0 { (n + o.live_start_index).max(0) } else { o.live_start_index.min(n - 1) };
    pl.media_sequence + idx as u64
}

pub struct SegmentStream {
    loader: Loader,
    url: String,
    pl: MediaPlaylist,
    opts: HlsOptions,
    /// Media sequence number of the next segment to open.
    next_seq: u64,
    cur: Option<ByteStream>,
    cur_seq: u64,
    /// Initialization section bytes still to deliver before the current segment.
    init: Vec<u8>,
    init_pos: usize,
    last_map: Option<Arc<Map>>,
    keys: HashMap<String, [u8; 16]>,
    last_load: Instant,
    reload_interval: Duration,
    opened_any: bool,
    last_err: Option<io::Error>,
    failed_reloads: u32,
}

fn fatal(e: &io::Error) -> bool {
    e.kind() == io::ErrorKind::Unsupported
}

impl SegmentStream {
    pub fn new(loader: Loader, url: &str, pl: MediaPlaylist, start_seq: u64, opts: HlsOptions) -> SegmentStream {
        let reload_interval = default_interval(&pl);
        SegmentStream {
            loader,
            url: url.to_string(),
            pl,
            opts,
            next_seq: start_seq,
            cur: None,
            cur_seq: start_seq,
            init: Vec::new(),
            init_pos: 0,
            last_map: None,
            keys: HashMap::new(),
            last_load: Instant::now(),
            reload_interval,
            opened_any: false,
            last_err: None,
            failed_reloads: 0,
        }
    }

    fn key_bytes(&mut self, key: &Key) -> io::Result<[u8; 16]> {
        if key.method != "AES-128" {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("hls: unsupported segment encryption method {}", key.method),
            ));
        }
        if let Some(k) = self.keys.get(&key.uri) {
            return Ok(*k);
        }
        if key.uri.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "hls: #EXT-X-KEY without a URI"));
        }
        let (data, _) = self.loader.read_all(&key.uri, 4096)?;
        let k: [u8; 16] = data.as_slice().try_into().map_err(|_| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("hls: key {} is {} bytes long, expected 16", key.uri, data.len()),
            )
        })?;
        self.keys.insert(key.uri.clone(), k);
        Ok(k)
    }

    fn open_resource(
        &mut self,
        uri: &str,
        range: Option<(u64, u64)>,
        key: Option<&Key>,
        seq: u64,
    ) -> io::Result<ByteStream> {
        // Resolve the key first so that an unsupported method is reported before any download.
        let crypt = match key {
            Some(k) => Some((self.key_bytes(k)?, k.iv.unwrap_or_else(|| sequence_iv(seq)))),
            None => None,
        };
        verbose!("hls: opening '{uri}' for reading");
        let raw = self.loader.open(uri, range)?;
        Ok(match crypt {
            Some((k, iv)) => Box::new(AesCbcReader::new(raw, &k, &iv)),
            None => raw,
        })
    }

    fn open_segment(&mut self, seg: &Segment, seq: u64) -> io::Result<()> {
        let new_map = match (&seg.map, &self.last_map) {
            (Some(a), Some(b)) => !Arc::ptr_eq(a, b) && a != b,
            (Some(_), None) => true,
            _ => false,
        };
        let mut init = Vec::new();
        if new_map {
            let map = seg.map.clone().unwrap();
            let mut r = self.open_resource(&map.uri, map.byterange, map.key.as_deref(), seq)?;
            r.by_ref().take(MAX_INIT as u64).read_to_end(&mut init)?;
        }
        let stream = self.open_resource(&seg.uri, seg.byterange, seg.key.as_deref(), seq)?;
        if new_map {
            self.last_map = seg.map.clone();
            self.init = init;
            self.init_pos = 0;
        }
        self.cur = Some(stream);
        self.cur_seq = seq;
        self.opened_any = true;
        Ok(())
    }

    fn reload(&mut self) -> io::Result<()> {
        let before = (self.pl.media_sequence, self.pl.segments.len());
        match load_playlist(&self.loader, &self.url) {
            Ok((Playlist::Media(pl), _)) => {
                self.failed_reloads = 0;
                self.last_load = Instant::now();
                let changed = (pl.media_sequence, pl.segments.len()) != before;
                self.pl = pl;
                // No news: poll faster, as ffmpeg and the HLS specification do.
                self.reload_interval = if changed {
                    default_interval(&self.pl)
                } else {
                    Duration::from_secs_f64((self.pl.target_duration / 2.0).clamp(0.2, 60.0))
                };
                Ok(())
            }
            Ok((Playlist::Master(_), _)) => {
                Err(io::Error::new(io::ErrorKind::InvalidData, format!("{}: turned into a master playlist", self.url)))
            }
            Err(e) => {
                self.failed_reloads += 1;
                self.last_load = Instant::now();
                if self.failed_reloads > self.opts.max_reload {
                    return Err(e);
                }
                warning!("hls: failed to reload playlist ({e}); keeping the previous one");
                Ok(())
            }
        }
    }

    /// Open the next segment. `Ok(false)` at the end of the stream.
    fn advance(&mut self) -> io::Result<bool> {
        let mut idle_reloads = 0u32;
        loop {
            let live = !self.pl.endlist;
            if live && self.last_load.elapsed() >= self.reload_interval {
                let end_before = self.pl.media_sequence + self.pl.segments.len() as u64;
                self.reload()?;
                let end = self.pl.media_sequence + self.pl.segments.len() as u64;
                if end < self.next_seq && end < end_before {
                    // The sequence numbers went backwards: the origin restarted.
                    warning!("hls: the playlist sequence numbers were reset; restarting at the live edge");
                    self.next_seq = start_sequence(&self.pl, &self.opts);
                }
                if end <= self.next_seq {
                    idle_reloads += 1;
                }
            }
            if self.next_seq < self.pl.media_sequence {
                warning!(
                    "hls: skipping {} segments ahead, expired from the playlist",
                    self.pl.media_sequence - self.next_seq
                );
                self.next_seq = self.pl.media_sequence;
            }
            let idx = (self.next_seq - self.pl.media_sequence) as usize;
            if let Some(seg) = self.pl.segments.get(idx).cloned() {
                let seq = self.next_seq;
                self.next_seq += 1;
                let mut attempt = 0;
                loop {
                    match self.open_segment(&seg, seq) {
                        Ok(()) => return Ok(true),
                        Err(e) if fatal(&e) => return Err(e),
                        Err(e) => {
                            if attempt < self.opts.seg_max_retry {
                                attempt += 1;
                                warning!("hls: segment {seq} failed to open ({e}); retry {attempt}");
                                continue;
                            }
                            warning!("hls: failed to open segment {seq} ({e}); skipping it");
                            self.last_err = Some(e);
                            break;
                        }
                    }
                }
                continue;
            }
            if !live {
                return Ok(false);
            }
            if idle_reloads > self.opts.max_reload {
                verbose!("hls: no new segments after {} playlist reloads; ending the stream", idle_reloads - 1);
                return Ok(false);
            }
            let wait = self.reload_interval.saturating_sub(self.last_load.elapsed());
            if !wait.is_zero() {
                std::thread::sleep(wait.min(Duration::from_millis(100)));
            }
        }
    }
}

fn default_interval(pl: &MediaPlaylist) -> Duration {
    let d = pl.segments.last().map(|s| s.duration).filter(|d| *d > 0.0).unwrap_or(pl.target_duration);
    Duration::from_secs_f64(d.clamp(0.2, 60.0))
}

impl Read for SegmentStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        loop {
            if self.init_pos < self.init.len() {
                let n = buf.len().min(self.init.len() - self.init_pos);
                buf[..n].copy_from_slice(&self.init[self.init_pos..self.init_pos + n]);
                self.init_pos += n;
                if self.init_pos == self.init.len() {
                    self.init = Vec::new();
                    self.init_pos = 0;
                }
                return Ok(n);
            }
            if let Some(cur) = self.cur.as_mut() {
                match cur.read(buf) {
                    Ok(0) => self.cur = None,
                    Ok(n) => return Ok(n),
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(e) => {
                        self.cur = None;
                        if self.last_map.is_some() {
                            // A fragment cut short cannot be resynchronized.
                            warning!("hls: error while reading segment {} ({e})", self.cur_seq);
                            return Err(e);
                        }
                        warning!(
                            "hls: error while reading segment {} ({e}); continuing with the next one",
                            self.cur_seq
                        );
                        self.last_err = Some(e);
                    }
                }
            }
            if !self.advance()? {
                if !self.opened_any {
                    if let Some(e) = self.last_err.take() {
                        return Err(io::Error::new(e.kind(), format!("hls: no segment could be read: {e}")));
                    }
                }
                return Ok(0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pl(n: usize, endlist: bool) -> MediaPlaylist {
        MediaPlaylist {
            target_duration: 2.0,
            media_sequence: 100,
            endlist,
            playlist_type: None,
            segments: (0..n)
                .map(|i| Segment {
                    uri: format!("s{i}.ts"),
                    duration: 2.0,
                    byterange: None,
                    key: None,
                    map: None,
                    discontinuity: false,
                })
                .collect(),
        }
    }

    #[test]
    fn start_sequence_follows_live_start_index() {
        let o = HlsOptions::default();
        assert_eq!(start_sequence(&pl(10, true), &o), 100);
        assert_eq!(start_sequence(&pl(10, false), &o), 107);
        assert_eq!(start_sequence(&pl(2, false), &o), 100);
        assert_eq!(start_sequence(&pl(0, false), &o), 100);
        let first = HlsOptions { live_start_index: 0, ..HlsOptions::default() };
        assert_eq!(start_sequence(&pl(10, false), &first), 100);
        let far = HlsOptions { live_start_index: 50, ..HlsOptions::default() };
        assert_eq!(start_sequence(&pl(10, false), &far), 109);
        let last = HlsOptions { live_start_index: -1, ..HlsOptions::default() };
        assert_eq!(start_sequence(&pl(10, false), &last), 109);
    }
}
