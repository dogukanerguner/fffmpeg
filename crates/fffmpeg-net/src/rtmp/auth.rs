//! User name and password for the `connect` command: the challenge and response schemes
//! `adobe` (Adobe Media Server, Wowza, MediaMTX) and `llnw` (Limelight).
//!
//! The server refuses the first `connect` and names a scheme in the description of the
//! error, refuses the second one, which names the user, with a challenge, and accepts the
//! third if the response is right. Every attempt is a connection of its own, and what the
//! client has to say is a query behind the application name. The password itself is never
//! sent.
use crate::md5::md5;

/// What to do about a refused `connect`.
#[derive(Debug, PartialEq)]
pub enum Next {
    /// Connect again with this query behind the application name.
    Retry(String),
    /// It is no use, and why.
    Fail(&'static str),
    /// The refusal is not about authentication.
    NotAuth,
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|b| format!("{b:02x}")).collect()
}

/// The value of `key` in the query part of the server's text.
fn value<'a>(text: &'a str, key: &str) -> Option<&'a str> {
    let query = text.split_once('?')?.1;
    query.split('&').find_map(|p| p.trim().strip_prefix(key)?.strip_prefix('='))
}

/// Read a refusal. `user`: name and password as they are in the URL; `nonce`: eight hex
/// digits of our own.
pub fn next(description: &str, user: Option<(&str, &str)>, app: &str, nonce: &str) -> Next {
    let scheme = match () {
        _ if description.contains("authmod=adobe") => "adobe",
        _ if description.contains("authmod=llnw") => "llnw",
        _ if description.contains("code=403 need auth") => {
            return Next::Fail("the server wants an authentication scheme that is not supported")
        }
        _ => return Next::NotAuth,
    };
    match value(description, "reason") {
        Some("authfailed") => return Next::Fail("wrong user name or password"),
        Some("nosuchuser") => return Next::Fail("the server does not know this user"),
        _ => {}
    }
    let Some((name, password)) = user else {
        return Next::Fail("the server wants a user name and password (rtmp://user:password@host/...)");
    };
    if value(description, "reason") != Some("needauth") {
        return Next::Retry(format!("authmod={scheme}&user={name}"));
    }
    if scheme == "adobe" {
        let salt = value(description, "salt").unwrap_or("");
        let opaque = value(description, "opaque").filter(|o| !o.is_empty());
        let first = crate::base64(&md5(format!("{name}{salt}{password}").as_bytes()));
        let theirs = opaque.or(value(description, "challenge")).unwrap_or("");
        let response = crate::base64(&md5(format!("{first}{theirs}{nonce}").as_bytes()));
        let mut q = format!("authmod=adobe&user={name}&challenge={nonce}&response={response}");
        if let Some(o) = opaque {
            q.push_str(&format!("&opaque={o}"));
        }
        return Next::Retry(q);
    }
    // HTTP digest authentication with fixed realm, method and quality of protection
    let theirs = value(description, "nonce").unwrap_or("");
    let app = app.split('?').next().unwrap_or("");
    let instance = if app.contains('/') { "" } else { "/_definst_" };
    let h1 = hex(&md5(format!("{name}:live:{password}").as_bytes()));
    let h2 = hex(&md5(format!("publish:/{app}{instance}").as_bytes()));
    let response = hex(&md5(format!("{h1}:{theirs}:00000001:{nonce}:auth:{h2}").as_bytes()));
    Next::Retry(format!("authmod=llnw&user={name}&nonce={theirs}&cnonce={nonce}&nc=00000001&response={response}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The responses were captured from ffmpeg 8.1.
    #[test]
    fn responses() {
        let joe = Some(("joe", "s3cret"));
        let need = "[ AccessManager.Reject ] : [ code=403 need auth; authmod=adobe ] : ";
        assert_eq!(next(need, joe, "app", ""), Next::Retry("authmod=adobe&user=joe".into()));
        assert!(matches!(next(need, None, "app", ""), Next::Fail(_)));
        let ask =
            "[ AccessManager.Reject ] : [ authmod=adobe ] : ?reason=needauth&user=joe&salt=c2FsdA==&challenge=Y2hhbA==";
        assert_eq!(
            next(&format!("{ask}&opaque=b3Bh"), joe, "app", "7d5e688e"),
            Next::Retry(
                "authmod=adobe&user=joe&challenge=7d5e688e&response=MYUnyM+W/jbtqsdwVF3cKQ==&opaque=b3Bh".into()
            )
        );
        assert_eq!(
            next(ask, joe, "app", "44a39b47"),
            Next::Retry("authmod=adobe&user=joe&challenge=44a39b47&response=hTnjagGEve7PM5EGz8qswA==".into())
        );
        let ask = "[ AccessManager.Reject ] : [ authmod=llnw ] : ?reason=needauth&user=joe&nonce=abcdef0123";
        for (app, own, response) in [
            ("app", "30166b72", "03f932494795e624ef0f3d1b24764060"),
            ("app/inst", "d2747fb8", "275e66eb94cac68686f189fd0f892c6b"),
        ] {
            let q = format!("authmod=llnw&user=joe&nonce=abcdef0123&cnonce={own}&nc=00000001&response={response}");
            assert_eq!(next(ask, joe, app, own), Next::Retry(q));
        }
    }

    #[test]
    fn dead_ends() {
        let joe = Some(("joe", "x"));
        let no = |d: &str| matches!(next(d, joe, "app", ""), Next::Fail(_));
        assert!(no("[ AccessManager.Reject ] : [ authmod=adobe ] : ?reason=authfailed&opaque=vgoAAA=="));
        assert!(no("[ AccessManager.Reject ] : [ authmod=adobe ] : ?reason=nosuchuser"));
        assert!(no("[ code=403 need auth; authmod=other ]"));
        assert_eq!(next("no such application", joe, "app", ""), Next::NotAuth);
    }
}
