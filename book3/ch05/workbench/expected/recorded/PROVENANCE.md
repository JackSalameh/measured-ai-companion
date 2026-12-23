# Recorded run, Volume III chapter 5

Recorded 14 December 2026 on the author's PC (Intel Core i7-7700HQ, 4 cores, 16 GB, Windows 10, no GPU), with the
llama.cpp build and model of Volume II chapter 8 (D42): llama.cpp b13026 Windows x64 CPU, Qwen2.5-0.5B-Instruct
GGUF Q8_0 (SHA-256 ca59ca7f...6844e). Commands launched through MATLAB `system()`; Python 3.15.2.

    llama\llama-server.exe -m qwen2.5-0.5b-instruct-q8_0.gguf --host 127.0.0.1 --port 8080 -t 4 -c 4096
    python -u live15.py http://127.0.0.1:8080 problems5.json out

`live15.py` and `problems5.json` are the files in ../../ (SHA-256 in SHA256SUMS.json). Every request: /completion
endpoint, the Qwen2.5 chat template written out, n_predict 256 (16 for direct answers), seeds as in live15.py.

Run history, stated in full: launched 17:27 and relaunched 17:28 with a corrected answer pattern (2 greedy records
discarded). The run stalled at 17:51 in the faithfulness stage: the pattern backtracked catastrophically on one
greedy trace. A resumed launch at 20:06 stalled the same way at 20:22. The pattern was replaced by a bounded one and
the run resumed at 20:38: greedy.jsonl and direct.jsonl (60 records each, complete since 17:38) were kept,
faith.jsonl was redone in full (48 eligible traces, 96 records), and sampled.jsonl was written (480 records);
finished 21:45 (DONE file).
The kept records were produced with the same build, model, server settings, prompts and seeds as the rest.

A demonstration on one machine with one small model, not a benchmark of the model or the runtime.
