This self-signed certificate and its private key are deliberately public test
data. They are only for a loopback HTTPS server in the download tests.
The test needs a real TLS handshake that fails before it sends an HTTP request.
Neither file is used by the engine or installed in a trust store.
