/// Install AWS-LC before constructing TLS clients. Rustls cannot choose a
/// default when both AWS-LC and the ring provider used by async-nats are linked.
pub fn install_default_crypto_provider() {
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
}

/// TLS settings for downloads from the internet. A certificate whose issuer the
/// built-in list doesn't know is also checked against the computer's own list,
/// so that downloads work where a company network or an antivirus program
/// inspects connections.
pub(crate) fn download_config() -> Result<rustls::ClientConfig, rustls::Error> {
    cortexkit_tls::client_config(std::sync::Arc::new(
        rustls::crypto::aws_lc_rs::default_provider(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustls::NamedGroup;

    #[test]
    fn downloads_prefer_hybrid_tls_with_x25519_fallback() {
        let config = download_config().unwrap();
        let groups = &config.crypto_provider().kx_groups;

        assert_eq!(
            groups.first().map(|g| g.name()),
            Some(NamedGroup::X25519MLKEM768)
        );
        assert!(groups.iter().any(|g| g.name() == NamedGroup::X25519));
    }
}
