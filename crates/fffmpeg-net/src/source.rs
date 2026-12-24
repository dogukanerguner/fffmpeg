//! Uniform access to local files and network resources for the HLS demuxer.
use fffmpeg_core::{Error, Options, Result};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};

pub type ByteStream = Box<dyn Read + Send + Sync>;

/// Opens playlists, keys and segments, from disk or over HTTP, with one set of options.
/// Network connections are shared between all requests made through one loader.
#[derive(Clone)]
pub struct Loader {
    #[cfg(feature = "http")]
    client: crate::http::HttpClient,
}

fn local_path(url: &str) -> &str {
    url.strip_prefix("file://").or_else(|| url.strip_prefix("file:")).unwrap_or(url)
}

fn with_name(url: &str, e: io::Error) -> io::Error {
    io::Error::new(e.kind(), format!("{url}: {e}"))
}

impl Loader {
    pub fn new(options: &Options) -> Result<Loader> {
        #[cfg(not(feature = "http"))]
        let _ = options;
        Ok(Loader {
            #[cfg(feature = "http")]
            client: crate::http::HttpClient::from_options(options)?,
        })
    }

    fn check_scheme(url: &str) -> io::Result<()> {
        match crate::url::url_scheme(url).as_deref() {
            None | Some("file") => Ok(()),
            #[cfg(feature = "http")]
            Some("http") | Some("https") => Ok(()),
            Some(s) => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("{url}: the '{s}' protocol is not available in this build"),
            )),
        }
    }

    /// Read a small resource completely. Returns the bytes and the final URL (after redirects).
    pub fn read_all(&self, url: &str, limit: usize) -> io::Result<(Vec<u8>, String)> {
        Self::check_scheme(url)?;
        #[cfg(feature = "http")]
        if crate::url::is_network_url(url) {
            return self.client.get_all(url, limit);
        }
        let path = local_path(url);
        let mut data = Vec::new();
        File::open(path).map_err(|e| with_name(path, e))?.take(limit as u64 + 1).read_to_end(&mut data)?;
        if data.len() > limit {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{path}: larger than {limit} bytes")));
        }
        Ok((data, url.to_string()))
    }

    /// Open a resource, or the byte range `(offset, length)` of it, as a forward stream.
    pub fn open(&self, url: &str, window: Option<(u64, u64)>) -> io::Result<ByteStream> {
        Self::check_scheme(url)?;
        #[cfg(feature = "http")]
        if crate::url::is_network_url(url) {
            return Ok(Box::new(self.client.open(url, window)?));
        }
        let path = local_path(url);
        let mut f = File::open(path).map_err(|e| with_name(path, e))?;
        match window {
            Some((off, len)) => {
                f.seek(SeekFrom::Start(off)).map_err(|e| with_name(path, e))?;
                Ok(Box::new(f.take(len)))
            }
            None => Ok(Box::new(f)),
        }
    }
}

/// Convert an I/O error from the loader into the crate error type.
pub fn io_err(e: io::Error) -> Error {
    Error::Io(e)
}
