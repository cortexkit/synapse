use std::error::Error;

pub(crate) fn build() -> Result<reqwest::Client, Box<dyn Error>> {
    Ok(reqwest::Client::builder()
        .use_preconfigured_tls(crate::tls::download_config()?)
        .redirect(reqwest::redirect::Policy::limited(10))
        .build()?)
}

#[cfg(test)]
mod tests {
    #[tokio::test]
    #[ignore = "needs the internet; run it after a change to the TLS or proxy settings"]
    async fn the_model_server_answers_through_this_client() {
        let url = "https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/resolve/main/config.json";
        let reply = super::build().unwrap().get(url).send().await.unwrap();
        assert_eq!(reply.status(), 200);
        assert!(reply.text().await.unwrap().contains("qwen3"));
    }
}
