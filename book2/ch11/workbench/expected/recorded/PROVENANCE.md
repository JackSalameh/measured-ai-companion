# Provenance of the chapter 11 recorded run

Author's PC (the machine of chapter 8), llama.cpp release b13026 `llama-server`, model file
qwen2.5-0.5b-instruct-q4_k_m.gguf (checksum in ch08 PROVENANCE), `-t 4 -c 8192`, 127.0.0.1:8080, chat endpoint.
Requests from `live11.py` (standard library only; identical to the repository copy): for each of the 300 invoices,
its plain text and its layout text (the files in text_plain/ and text_layout/, copied to the PC as ch11pc.zip), one
prompt asking for the seven fields, a server-enforced JSON schema (the seven fields, strings or null, no other keys),
temperature 0, seed 1100, at most 160 answer tokens. Started from `run11.bat` through MATLAB `system()` on the author's
PC, 9 Dec 2026, within the author's request to write chapters 9 to 12; server stopped at the end (taskkill).

| File | Content |
|---|---|
| run11_extract.jsonl | 600 answers (300 invoices x 2 texts): file, mode, the answer text, finish reason (all "stop"), latency (mean 4.77 s) |

All 600 answers parse as JSON. In 54 values the model wrote the text "null", "none" or "N/A" instead of a JSON null;
the scorer (rules11.normalise) counts these as empty, a rule fixed after the run was read and stated in the chapter.
SHA256SUMS.json holds the checksum.
