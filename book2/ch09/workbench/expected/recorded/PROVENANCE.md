# Provenance of the chapter 9 recorded runs

All runs: author's PC (the machine of chapter 8), llama.cpp release b13026 `llama-server`, model file
qwen2.5-0.5b-instruct-q4_k_m.gguf (checksum in ch08 PROVENANCE), started with `-t 4 -c 8192` on 127.0.0.1:8080,
requests through the OpenAI-compatible endpoint /v1/chat/completions, temperature 0, seed 9100, max_tokens 64.

| File | Program and mode | Recorded | Content |
|---|---|---|---|
| run9_validate.jsonl | wb2_9_b_validate.py live | 2026-12-06 | task A: 60 tickets (seed 9101), prompt with example values, retry on failure, constrained (response_format json_schema); task B: 20 tool-call questions (seed 9102) |
| run9_validate2.jsonl | wb2_9_b_validate.py live2 | 2026-12-08 | task A again, prompt in words (PROMPT_A2), retry on failure; added after the first run showed the example value copied |
| run9_needle.jsonl | ex9_needle.py live | 2026-12-08 | 60 questions: 80, 160, 360 tickets x 5 positions x 4 distinct tickets; context tokens by /tokenize, n_ctx by /props |

The 8 Dec runs were started from MATLAB (`system`) on the author's PC through the session's MATLAB connection, with the
author's go-ahead to finish chapter 9; the server was stopped afterwards (taskkill). Replay mode of each program reads these
files; SHA256SUMS.json holds their checksums.
