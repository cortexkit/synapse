/// Install AWS-LC before constructing TLS clients. Rustls cannot choose a
/// default when both AWS-LC and the ring provider used by async-nats are linked.
pub fn install_default_crypto_provider() {
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustls::{ClientConfig, NamedGroup, RootCertStore};

    #[test]
    fn default_client_prefers_hybrid_tls_with_x25519_fallback() {
        install_default_crypto_provider();
        let config = ClientConfig::builder()
            .with_root_certificates(RootCertStore::empty())
            .with_no_client_auth();
        let groups = &config.crypto_provider().kx_groups;

        assert_eq!(
            groups.first().map(|g| g.name()),
            Some(NamedGroup::X25519MLKEM768)
        );
        assert!(groups.iter().any(|g| g.name() == NamedGroup::X25519));
    }
}
