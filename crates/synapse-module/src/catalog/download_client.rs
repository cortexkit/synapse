pub(crate) fn build() -> Result<reqwest::Client, reqwest::Error> {
    crate::tls::install_default_crypto_provider();
    reqwest::Client::builder()
        .use_rustls_tls()
        .redirect(reqwest::redirect::Policy::limited(10))
        .build()
}
