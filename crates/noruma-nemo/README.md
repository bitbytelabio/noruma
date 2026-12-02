# noruma-nemo

Pure-Rust long-term memory engine for `noruma` (ported from `oh-my-pi`'s `mnemopi` architecture) backed by async SQLx (`sqlite` FTS5 + WAL and `postgres` schema-isolated `TSVECTOR`/`GIN`), hybrid & 5-voice Polyphonic RRF recall, `EpisodicGraph`, SHMR consolidation, and pluggable embeddings (OpenAI-compatible HTTP + optional local ONNX `fastembed`).
