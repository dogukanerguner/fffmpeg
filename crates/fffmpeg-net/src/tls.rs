//! TLS configurations (rustls): the bundled Mozilla roots by default, and the options
//! ffmpeg's `tls` protocol has for other certificates.
use fffmpeg_core::{Error, Options, Result};
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use std::io;
use std::sync::{Arc, OnceLock};

// The ring provider is chosen on purpose (rustls marks it deprecated in favour of aws-lc-rs,
// which needs CMake and a C++ toolchain to build).
#[allow(deprecated)]
fn provider() -> Arc<rustls::crypto::CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

fn with_roots(roots: rustls::RootCertStore) -> Arc<rustls::ClientConfig> {
    let cfg = rustls::ClientConfig::builder_with_provider(provider())
        .with_safe_default_protocol_versions()
        .expect("default TLS protocol versions")
        .with_root_certificates(roots)
        .with_no_client_auth();
    Arc::new(cfg)
}

/// The usual client configuration: certificates are verified against the bundled roots.
pub fn default_client() -> Arc<rustls::ClientConfig> {
    static CONFIG: OnceLock<Arc<rustls::ClientConfig>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            let mut roots = rustls::RootCertStore::empty();
            roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
            with_roots(roots)
        })
        .clone()
}

/// `-tls_verify 0`: any certificate will do. The connection is encrypted, but nothing is
/// known about who is at the other end.
#[derive(Debug)]
struct AcceptAny(Arc<rustls::crypto::CryptoProvider>);

impl rustls::client::danger::ServerCertVerifier for AcceptAny {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &rustls::pki_types::ServerName<'_>,
        _ocsp_response: &[u8],
        _now: rustls::pki_types::UnixTime,
    ) -> std::result::Result<rustls::client::danger::ServerCertVerified, rustls::Error> {
        Ok(rustls::client::danger::ServerCertVerified::assertion())
    }
    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> std::result::Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls12_signature(message, cert, dss, &self.0.signature_verification_algorithms)
    }
    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        dss: &rustls::DigitallySignedStruct,
    ) -> std::result::Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::crypto::verify_tls13_signature(message, cert, dss, &self.0.signature_verification_algorithms)
    }
    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        self.0.signature_verification_algorithms.supported_schemes()
    }
}

fn first<'a>(options: &'a Options, names: &[&str]) -> Option<&'a str> {
    names.iter().find_map(|n| options.get(n)).filter(|v| !v.is_empty())
}

pub(crate) fn certificates(path: &str) -> Result<Vec<CertificateDer<'static>>> {
    let certs = CertificateDer::pem_file_iter(path)
        .and_then(|i| i.collect::<std::result::Result<Vec<_>, _>>())
        .map_err(|e| Error::arg(format!("{path}: cannot read certificates: {e}")))?;
    if certs.is_empty() {
        return Err(Error::arg(format!("{path}: no certificate in this file (PEM is expected)")));
    }
    Ok(certs)
}

pub(crate) fn private_key(path: &str) -> Result<PrivateKeyDer<'static>> {
    PrivateKeyDer::from_pem_file(path).map_err(|e| Error::arg(format!("{path}: cannot read the private key: {e}")))
}

/// Client configuration from `-tls_verify` / `-verify` (on unless set to 0) and
/// `-ca_file` / `-cafile`, which replaces the bundled roots.
pub fn client(options: &Options) -> Result<Arc<rustls::ClientConfig>> {
    let verify = !matches!(first(options, &["tls_verify", "verify"]), Some("0" | "false" | "no" | "off"));
    let ca = first(options, &["ca_file", "cafile"]);
    if !verify {
        let p = provider();
        let cfg = rustls::ClientConfig::builder_with_provider(p.clone())
            .with_safe_default_protocol_versions()
            .expect("default TLS protocol versions")
            .dangerous()
            .with_custom_certificate_verifier(Arc::new(AcceptAny(p)))
            .with_no_client_auth();
        return Ok(Arc::new(cfg));
    }
    let Some(path) = ca else { return Ok(default_client()) };
    let mut roots = rustls::RootCertStore::empty();
    for c in certificates(path)? {
        roots.add(c).map_err(|e| Error::arg(format!("{path}: unusable certificate: {e}")))?;
    }
    Ok(with_roots(roots))
}

/// Server configuration (listen mode) from `-cert_file` / `-cert` and `-key_file` / `-key`.
pub fn server(url: &str, options: &Options) -> Result<Arc<rustls::ServerConfig>> {
    let need = |names: &[&str]| {
        first(options, names).ok_or_else(|| {
            Error::arg(format!(
                "{url}: listening with TLS needs -cert_file and -key_file (PEM), -{} is missing",
                names[0]
            ))
        })
    };
    let (cert, key) = (need(&["cert_file", "cert"])?, need(&["key_file", "key"])?);
    let certs = certificates(cert)?;
    let key = private_key(key)?;
    let cfg = rustls::ServerConfig::builder_with_provider(provider())
        .with_safe_default_protocol_versions()
        .expect("default TLS protocol versions")
        .with_no_client_auth()
        .with_single_cert(certs, key)
        .map_err(|e| Error::arg(format!("{url}: certificate and key cannot be used: {e}")))?;
    Ok(Arc::new(cfg))
}

/// What a client session with `host` needs besides the configuration.
pub fn client_session(cfg: Arc<rustls::ClientConfig>, host: &str) -> io::Result<rustls::ClientConnection> {
    let name = rustls::pki_types::ServerName::try_from(host.to_string())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, format!("invalid TLS server name '{host}'")))?;
    rustls::ClientConnection::new(cfg, name)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("TLS setup failed: {e}")))
}
