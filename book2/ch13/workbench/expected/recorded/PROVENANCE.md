# Provenance of the chapter 13 recorded run

Author's PC (the machine of chapter 8), llama.cpp release b13026 `llama-server`, model file
qwen2.5-0.5b-instruct-q4_k_m.gguf (checksum in ch08 PROVENANCE), `-t 4 -c 8192`, 127.0.0.1:8080, chat endpoint.
Requests from `live13.py` with `spec13.py` (standard library only; identical to the repository copies): ten samples
for each of two prompts (vague; specified, with examples), temperature 0.8, seeds 1301 to 1310, at most 500 answer
tokens, no schema. Started through `run13.bat` from MATLAB `system()` on the author's PC, 9 Dec 2026, within the
author's request to write chapters 12 to 14; server stopped at the end (taskkill). Only the text is recorded; the code
was never run on the PC. It runs in the workbench in a separate, isolated Python process with a time limit.

| File | Content |
|---|---|
| run13_code.jsonl | 20 replies: prompt, seed, text, finish reason (19 "stop", 1 "length"), completion tokens, latency |
