//! URL helpers: scheme detection and relative reference resolution (RFC 3986 section 5),
//! for both network URLs and local paths.
pub use fffmpeg_core::io::{is_network_url, url_scheme};

/// Remove `.` and `..` segments from an absolute path.
fn normalize_path(path: &str) -> String {
    let mut out: Vec<&str> = Vec::new();
    let trailing = path.ends_with('/') || path.ends_with("/.") || path.ends_with("/..");
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                out.pop();
            }
            s => out.push(s),
        }
    }
    let mut s = String::from("/");
    s.push_str(&out.join("/"));
    if trailing && !s.ends_with('/') {
        s.push('/');
    }
    s
}

/// Split a network URL into `(scheme://authority, path, query-and-fragment)`.
fn split_url(url: &str) -> (&str, &str, &str) {
    let after = url.find("://").map_or(0, |i| i + 3);
    let path_start = url[after..].find(['/', '?', '#']).map_or(url.len(), |i| after + i);
    let (origin, rest) = url.split_at(path_start);
    let q = rest.find(['?', '#']).unwrap_or(rest.len());
    (origin, &rest[..q], &rest[q..])
}

/// Resolve `reference` (absolute URL, absolute path or relative path) against `base`
/// (the URL or file path of the document that contains it).
pub fn resolve(base: &str, reference: &str) -> String {
    let reference = reference.trim();
    if url_scheme(reference).is_some() {
        return reference.to_string();
    }
    if let Some(rest) = reference.strip_prefix("file:") {
        return rest.to_string();
    }
    if is_network_url(base) {
        let (origin, path, _) = split_url(base);
        if let Some(rest) = reference.strip_prefix("//") {
            let scheme = url_scheme(base).unwrap_or_default();
            return format!("{scheme}://{rest}");
        }
        if reference.is_empty() {
            return format!("{origin}{path}");
        }
        if reference.starts_with('?') || reference.starts_with('#') {
            return format!("{origin}{path}{reference}");
        }
        let q = reference.find(['?', '#']).unwrap_or(reference.len());
        let (rpath, rquery) = reference.split_at(q);
        let merged = if rpath.starts_with('/') {
            rpath.to_string()
        } else {
            let dir = path.rfind('/').map_or("/", |i| &path[..=i]);
            format!("{dir}{rpath}")
        };
        return format!("{origin}{}{rquery}", normalize_path(&merged));
    }
    // Local base: a file path (possibly written as file:...).
    let base = base.strip_prefix("file://").or_else(|| base.strip_prefix("file:")).unwrap_or(base);
    let p = std::path::Path::new(reference);
    if p.is_absolute() {
        return reference.to_string();
    }
    if p.has_root() {
        // Windows only: `/x` or `\x` without a drive stays on the drive of the base.
        return match std::path::Path::new(base).parent() {
            Some(dir) => dir.join(p).to_string_lossy().into_owned(),
            None => reference.to_string(),
        };
    }
    // The reference replaces the file name of the base. It is spliced in as text, so that
    // a playlist's `sub/seg.ts` keeps its forward slashes on every platform (Windows
    // accepts both separators, also mixed).
    match base.rfind(|c: char| c == '/' || (cfg!(windows) && c == '\\')) {
        Some(i) => format!("{}{reference}", &base[..=i]),
        None => reference.to_string(),
    }
}

#[cfg(feature = "sockets")]
pub(crate) fn percent_decoded(text: &str) -> String {
    let b = text.as_bytes();
    let (mut out, mut i) = (Vec::with_capacity(b.len()), 0);
    while i < b.len() {
        let code = (b[i] == b'%').then(|| text.get(i + 1..i + 3)).flatten();
        match code.and_then(|h| u8::from_str_radix(h, 16).ok()) {
            Some(c) => {
                out.push(c);
                i += 3;
            }
            None => {
                out.push(b[i]);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// `user:password` embedded in a URL, and the URL without it.
pub fn split_userinfo(url: &str) -> (String, Option<String>) {
    let Some(i) = url.find("://") else { return (url.to_string(), None) };
    let after = i + 3;
    let end = url[after..].find(['/', '?', '#']).map_or(url.len(), |j| after + j);
    match url[after..end].rfind('@') {
        Some(at) => {
            let info = url[after..after + at].to_string();
            (format!("{}{}", &url[..after], &url[after + at + 1..]), Some(info))
        }
        None => (url.to_string(), None),
    }
}

/// Host name of a network URL (no port, no user info), lower-cased.
pub fn host_of(url: &str) -> String {
    let (clean, _) = split_userinfo(url);
    let (origin, _, _) = split_url(&clean);
    let host = origin.split("://").nth(1).unwrap_or("");
    let host = if host.starts_with('[') {
        host.split(']').next().map(|h| &h[1..]).unwrap_or(host)
    } else {
        host.split(':').next().unwrap_or(host)
    };
    host.to_ascii_lowercase()
}

/// Path component of a network URL (`/` when empty).
pub fn path_of(url: &str) -> String {
    let (_, path, _) = split_url(url);
    if path.is_empty() {
        "/".to_string()
    } else {
        path.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_network_references() {
        let b = "https://example.com/a/b/index.m3u8?token=1";
        assert_eq!(resolve(b, "seg1.ts"), "https://example.com/a/b/seg1.ts");
        assert_eq!(resolve(b, "seg1.ts?x=2"), "https://example.com/a/b/seg1.ts?x=2");
        assert_eq!(resolve(b, "../c/seg.ts"), "https://example.com/a/c/seg.ts");
        assert_eq!(resolve(b, "./c/../d/seg.ts"), "https://example.com/a/b/d/seg.ts");
        assert_eq!(resolve(b, "/root/seg.ts"), "https://example.com/root/seg.ts");
        assert_eq!(resolve(b, "//cdn.example.org/x.ts"), "https://cdn.example.org/x.ts");
        assert_eq!(resolve(b, "http://other/x.ts"), "http://other/x.ts");
        assert_eq!(resolve(b, "?token=2"), "https://example.com/a/b/index.m3u8?token=2");
        assert_eq!(resolve("http://h", "x.ts"), "http://h/x.ts");
        assert_eq!(resolve("http://h:8080/p/", "../../../x.ts"), "http://h:8080/x.ts");
    }

    #[test]
    fn resolves_local_references() {
        assert_eq!(resolve("/a/b/index.m3u8", "seg.ts"), "/a/b/seg.ts");
        assert_eq!(resolve("/a/b/index.m3u8", "/abs/seg.ts"), "/abs/seg.ts");
        assert_eq!(resolve("index.m3u8", "seg.ts"), "seg.ts");
        assert_eq!(resolve("file:/a/index.m3u8", "sub/seg.ts"), "/a/sub/seg.ts");
        assert_eq!(resolve("/a/index.m3u8", "http://h/seg.ts"), "http://h/seg.ts");
        assert_eq!(resolve("/a/index.m3u8", "file:/x/seg.ts"), "/x/seg.ts");
    }

    #[test]
    fn url_parts() {
        assert_eq!(
            split_userinfo("http://u:p@host:81/x@y"),
            ("http://host:81/x@y".to_string(), Some("u:p".to_string()))
        );
        assert_eq!(split_userinfo("http://host/x"), ("http://host/x".to_string(), None));
        assert_eq!(host_of("https://U:p@Example.COM:8443/a"), "example.com");
        assert_eq!(host_of("http://[::1]:80/a"), "::1");
        assert_eq!(path_of("http://h/a/b?q"), "/a/b");
        assert_eq!(path_of("http://h"), "/");
    }
}
