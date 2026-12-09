# Provenance of the chapter 12 recorded runs

Author's PC (the machine of chapter 8), llama.cpp release b13026 `llama-server`, model file
qwen2.5-0.5b-instruct-q4_k_m.gguf (checksum in ch08 PROVENANCE), `-t 4 -c 8192`, 127.0.0.1:8080, chat endpoint.
Requests from `agent12.py` (standard library only), run as `python agent12.py <server> <out> [harness]`: for each of
the 20 tasks, attempt 1, then, if the checker rejected it, attempt 2 with the checker's generic message; each model
call asks for one JSON action under a server-enforced schema (temperature 0, seed 1200, at most 200 tokens); after each
attempt one self-check call (P(yes) from the first token's 10 most likely tokens). Started through `.bat` files from
MATLAB `system()` on the author's PC, 9 Dec 2026, within the author's request to write chapters 9 to 12; server
stopped after each run (taskkill).

| File | Harness | Content |
|---|---|---|
| run12_agent.jsonl | 1 (first design) | 40 attempts, 240 model calls; the PC copy of agent12.py predates the resume() helper, prompts identical (replay asserts it) |
| run12_agent_h2.jsonl | 2 (after reading run 1) | 40 attempts, 158 model calls: typed arguments per tool in the action schema, numbers accepted for amounts, no example identifiers in the descriptions, repeat guard, repeat-safe refunds |

SHA256SUMS.json holds the checksums.
