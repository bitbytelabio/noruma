# noruma-browser

Chrome DevTools Protocol (CDP) client, [ShardX](https://github.com/ProxyShard/ShardBrowser)
multi-profile anti-detect browser management, and the `Browser` tool for noruma.

## Features

- **Multi-profile isolation (`noruma-shardx`)**: 220+ bundled fingerprint templates,
  friendly profile aliases, declarative per-vector noise (`canvas`, `webgl`, `audio`,
  `client_rects`, `sensors`, `fonts`), persistent `user_data_dir` cookies/storage across
  restarts, SOCKS5 UDP/QUIC/WebRTC/geo proxy probing.
- **Trusted CA & MITM proxy support (`TrustedCaConfig`)**: accepts PEM bundles, raw DER
  `.der`/`.crt` certs (e.g. mitmproxy/Burp/Caido), `PUBLIC KEY` PEMs, or pre-computed
  SHA-256 SPKI pins globally (`BrowserOptions.trusted_ca`), per profile (`noruma_config.json`
  sidecar), or per launch/connect; computes RFC 5280 SPKI pins for Chromium
  `--ignore-certificate-errors-spki-list`, supports optional `ignore_cert_errors` + CDP
  `Security.setIgnoreCertificateErrors`, and trusts custom CAs on `https://`/`wss://` CDP.
- **Full-duplex async CDP client**: JSON-RPC request multiplexing, `flatten: true`
  multi-tab `sessionId` routing, 64 MiB messages (32 MiB frames) for screenshots, synchronous event hooks
  for loss-free console/network/dialog capture, and `Ctx` cancellation.
- **Engine-native human-like `Motion.*` input**: Fitts-law pointer glides, taps, drags,
  platform-accurate wheel/trackpad scroll, natural typing/keys, and mobile touch/pinch/
  orientation gestures, with automatic fallback to `Input.dispatch*` on plain Chromium.
- **AI-friendly `Browser` tool**: `@eN` accessibility snapshots, multimodal PNG/JPEG
  screenshots (`ContentBlock::Image`), live cookie/storage CRUD + JSON import/export
  (`0600` on Unix), origin policy enforcement, and raw `cdp` escape hatch.
