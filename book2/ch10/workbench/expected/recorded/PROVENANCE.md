# Provenance of the chapter 10 recorded runs

All runs: author's PC (the machine of chapter 8), llama.cpp release b13026 `llama-server`, model file
qwen2.5-0.5b-instruct-q4_k_m.gguf (checksum in ch08 PROVENANCE), `-t 4 -c 8192`, 127.0.0.1:8080; requests from
`live10.py` (standard library only) reading `plan10.json` (chunks of 60 words with overlap 20 and the hybrid BM25 +
LSA ranking, Lucene IDF, computed in the repository); temperature 0, seed 1000. Started from MATLAB `system()` on the
author's PC through the session's MATLAB connection, 9 Dec 2026, within the author's request to write chapters 9 to 12;
servers stopped after each batch (taskkill).

| File | Mode | Server flags | Content |
|---|---|---|---|
| run10_embed.jsonl | embed | `--embeddings --pooling mean` | 56 chunk vectors and 36 question vectors, 896 dimensions |
| run10_rerank.jsonl | rerank | chat | 360 P(yes) scores: hybrid top 10 per question; P(yes) = probability mass of "yes" among the first token's 10 most likely tokens (not normalised against "no") |
| run10_answer.jsonl | answer | chat | 36 answers from the reranked top 3 |
| run10_answer_hybrid.jsonl | answer_hybrid | chat | 36 answers from the hybrid top 3 |
| run10_planted.jsonl | planted | chat | 12 answers: Q01 to Q03 with the relevant chunk, a trap (X01 archived page or X02 community post) and D07-0, trap first or last |
| run10_judge.jsonl | judge | chat | 108 P(yes) scores: does each passage of a hybrid context support that answer |

The first rerank and answer files (9 Dec, 05:10 to 05:15) were made with the eq. 3.3 IDF and were replaced by the
runs above after the switch to Lucene's IDF changed the hybrid ranking of five questions; run10_embed.jsonl and
run10_planted.jsonl do not depend on the ranking and were kept. SHA256SUMS.json holds the checksums.
