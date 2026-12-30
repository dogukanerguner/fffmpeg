//! Where the files of the segmenting muxers go: local ones, or an HTTP server that takes each
//! of them in a request of its own.
use super::{strip_file_url, with_context};
use fffmpeg_core::{Error, Options, Result};

pub(crate) fn is_url(path: &str) -> bool {
    fffmpeg_core::io::protocol_of(path).is_some_and(|p| p != "file")
}

/// An HTTP server.
#[cfg(feature = "network")]
struct Server {
    client: fffmpeg_net::http::HttpClient,
    method: String,
    ignore_errors: bool,
}

#[cfg(not(feature = "network"))]
struct Server;

/// A file that is not complete yet.
pub(crate) enum Growing {
    File(std::fs::File, String),
    #[cfg(feature = "network")]
    Sent(fffmpeg_net::http::BodyWriter),
    /// The server did not take it (`-ignore_io_errors 1`).
    Lost,
}

pub(crate) struct Place {
    /// The muxer, for messages.
    who: &'static str,
    server: Option<Server>,
    /// `-hls_serve`: we give the files out ourselves; and what stands before their names.
    #[cfg(feature = "network")]
    serve: Option<(fffmpeg_net::serve::FileServer, String)>,
}

/// How far a playlist is, for those who wait for more of it.
pub(crate) struct Progress<'a> {
    pub segment: i64,
    pub parts: usize,
    pub target: i64,
    pub ended: bool,
    /// The part that comes next.
    pub hint: Option<&'a str>,
}

impl Place {
    /// For a muxer that writes to these names.
    pub(crate) fn new(who: &'static str, urls: &[Option<&String>], opts: &Options) -> Result<Place> {
        let Some(url) = urls.iter().flatten().find(|u| is_url(u)) else { return Ok(Place::with(who, None)) };
        #[cfg(feature = "network")]
        if urls.iter().flatten().all(|u| !is_url(u) || u.starts_with("http://") || u.starts_with("https://")) {
            let method = fffmpeg_net::http::upload_method(opts, "PUT")?;
            let server = Server {
                client: fffmpeg_net::http::HttpClient::from_options(opts)?,
                method,
                ignore_errors: opts.get_bool("ignore_io_errors", false),
            };
            return Ok(Place::with(who, Some(server)));
        }
        let _ = opts;
        Err(Error::unsupported(format!(
            "{who}: writing the playlist and segments to '{url}' is not supported (only local files and HTTP servers)"
        )))
    }

    fn with(who: &'static str, server: Option<Server>) -> Place {
        Place {
            who,
            server,
            #[cfg(feature = "network")]
            serve: None,
        }
    }

    /// Give out what is written to the directory of `url`, at `host:port`.
    #[cfg(feature = "network")]
    pub(crate) fn serve(&mut self, address: &str, url: &str) -> Result<()> {
        if self.is_server() {
            return Err(Error::arg(format!("{}: -hls_serve needs local files", self.who)));
        }
        let s = fffmpeg_net::serve::FileServer::new(address).map_err(|e| self.trouble(e))?;
        let (at, name) = (s.address(), super::basename(url));
        match at.ip() {
            ip if ip.is_loopback() => crate::log_info!("{}: serving http://{at}/{name} to this machine only", self.who),
            ip => {
                let host = if ip.is_unspecified() { format!("<this machine>:{}", at.port()) } else { at.to_string() };
                crate::log_info!(
                    "{}: serving http://{host}/{name} to everyone who can reach it (no TLS, no password)",
                    self.who
                );
            }
        }
        self.serve = Some((s, super::dirname(url).to_string()));
        Ok(())
    }

    #[cfg(not(feature = "network"))]
    pub(crate) fn serve(&mut self, _: &str, _: &str) -> Result<()> {
        Err(Error::unsupported(format!("{}: -hls_serve needs the 'network' feature of this build", self.who)))
    }

    pub(crate) fn serves(&self) -> bool {
        #[cfg(feature = "network")]
        return self.serve.is_some();
        #[cfg(not(feature = "network"))]
        false
    }

    /// The name of a file for those who fetch it.
    #[cfg(feature = "network")]
    fn served<'a>(&self, path: &'a str) -> Option<(&fffmpeg_net::serve::FileServer, &'a str)> {
        let (s, dir) = self.serve.as_ref()?;
        Some((s, path.strip_prefix(dir.as_str())?.trim_start_matches('/')))
    }

    /// A media playlist, for players that read it and those that wait for it.
    pub(crate) fn store_playlist(&self, path: &str, text: &str, at: Progress) -> Result<()> {
        self.store(path, text.as_bytes(), true)?;
        #[cfg(feature = "network")]
        if let Some((s, name)) = self.served(path) {
            let progress = fffmpeg_net::serve::Progress {
                segment: at.segment.max(0) as u64,
                parts: at.parts as u64,
                target: at.target.max(0) as u64,
                ended: at.ended,
            };
            let hint = at.hint.and_then(|h| self.served(h)).map(|h| h.1.to_string());
            s.playlist(name, text.into(), progress, hint);
        }
        let _ = (at.segment, at.parts, at.target, at.ended, at.hint);
        Ok(())
    }

    /// A complete file that was written without us.
    pub(crate) fn put(&self, path: &str) {
        #[cfg(feature = "network")]
        if let Some((s, name)) = self.served(path) {
            s.put(name, path.into());
        }
        let _ = path;
    }

    pub(crate) fn is_server(&self) -> bool {
        self.server.is_some()
    }

    /// An error of the server that `-ignore_io_errors 1` turns into a warning.
    pub(crate) fn excuse<T>(&self, r: Result<T>) -> Result<Option<T>> {
        match r {
            #[cfg(feature = "network")]
            Err(e) if self.server.as_ref().is_some_and(|s| s.ignore_errors) => {
                crate::log_warn!("{}: {e}", self.who);
                Ok(None)
            }
            r => r.map(Some),
        }
    }

    /// Write one complete file. Local files that players may be reading (`replace`) appear
    /// under their name only when they are complete.
    pub(crate) fn store(&self, path: &str, data: &[u8], replace: bool) -> Result<()> {
        let who = self.who;
        #[cfg(feature = "network")]
        if let (Some(s), true) = (&self.server, is_url(path)) {
            let r = s.client.send(path, &s.method, Some(data));
            return self.excuse(r.map_err(|e| self.trouble(e))).map(|_| ());
        }
        let tmp = if replace { format!("{path}.tmp") } else { path.to_string() };
        std::fs::write(&tmp, data).map_err(|e| with_context(format!("{who}: Failed to open file '{tmp}': {e}"), e))?;
        if replace {
            self.rename(&tmp, path)?;
        }
        self.put(path);
        Ok(())
    }

    fn rename(&self, tmp: &str, path: &str) -> Result<()> {
        std::fs::rename(tmp, path).map_err(|e| {
            let _ = std::fs::remove_file(tmp);
            with_context(format!("{}: failed to rename file {tmp} to {path}: {e}", self.who), e)
        })
    }

    /// Begin a file that is written while it is made. A server gets it in pieces and can pass them
    /// on; a local file has its name only when it is complete.
    pub(crate) fn open(&self, path: &str) -> Result<Growing> {
        #[cfg(feature = "network")]
        if let (Some(s), true) = (&self.server, is_url(path)) {
            let r = s.client.upload(path, &s.method).map_err(|e| self.trouble(e));
            return Ok(self.excuse(r)?.map_or(Growing::Lost, Growing::Sent));
        }
        let tmp = format!("{path}.tmp");
        match std::fs::File::create(&tmp) {
            Ok(f) => Ok(Growing::File(f, path.to_string())),
            Err(e) => Err(with_context(format!("{}: Failed to open file '{tmp}': {e}", self.who), e)),
        }
    }

    pub(crate) fn write(&self, to: &mut Growing, data: &[u8]) -> Result<()> {
        use std::io::Write;
        let r = match to {
            Growing::File(f, _) => f.write_all(data),
            #[cfg(feature = "network")]
            Growing::Sent(w) => w.write_all(data),
            Growing::Lost => Ok(()),
        };
        if self.excuse(r.map_err(|e| self.trouble(e)))?.is_none() {
            *to = Growing::Lost;
        }
        Ok(())
    }

    pub(crate) fn finish(&self, file: Growing) -> Result<()> {
        match file {
            Growing::File(f, path) => {
                drop(f);
                self.rename(&format!("{path}.tmp"), &path)?;
                self.put(&path);
                Ok(())
            }
            #[cfg(feature = "network")]
            Growing::Sent(mut w) => self.excuse(w.finish().map_err(|e| self.trouble(e))).map(|_| ()),
            Growing::Lost => Ok(()),
        }
    }

    fn trouble(&self, e: std::io::Error) -> Error {
        with_context(format!("{}: {e}", self.who), Error::Io(e))
    }

    /// Remove a segment that is not in the playlist any more; it may be gone already.
    pub(crate) fn remove(&self, path: &str) {
        #[cfg(feature = "network")]
        if let (Some(s), true) = (&self.server, is_url(path)) {
            if let Err(e) = s.client.send(path, "DELETE", None) {
                crate::log_warn!("{}: failed to delete old segment: {e}", self.who);
            }
            return;
        }
        #[cfg(feature = "network")]
        if let Some((s, name)) = self.served(path) {
            s.remove(name);
        }
        let _ = std::fs::remove_file(strip_file_url(path));
    }
}
