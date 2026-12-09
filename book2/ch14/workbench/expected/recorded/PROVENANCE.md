# Provenance of the chapter 14 recorded runs

Author's PC (the machine of chapter 8), llama.cpp release b13026 `llama-server`, model file
qwen2.5-0.5b-instruct-q4_k_m.gguf (checksum in ch08 PROVENANCE), `-t 4 -c 8192`, 127.0.0.1:8080, chat endpoint.
Requests from `live14.py` with `eval14.json` (standard library only; identical to the repository copies), temperature
0, seed 1400. Started through `run14.bat` from MATLAB `system()` on the author's PC, 9 Dec 2026, within the author's
request to write chapters 12 to 14; server stopped at the end (taskkill).

| File | Content |
|---|---|
| run14_judge.jsonl | 180 judgements: 90 pairs of eval14.json in both orders; P(A) and P(B) from the first token's 10 most likely tokens |
| run14_answer.jsonl | 36 answers with the changed answer prompt, on chapter 10's retrieved contexts (identical to run10_answer_hybrid) |
