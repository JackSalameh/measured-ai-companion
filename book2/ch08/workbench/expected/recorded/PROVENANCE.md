# Recorded run, Volume II chapter 8

Recorded 6 December 2026 on the author's PC: Intel Core i7-7700HQ @ 2.80 GHz (4 cores, 8 threads),
16 GB memory, Windows 10 (build 19045), no GPU. Commands run through MATLAB `system()`; Python 3.15.2.

Downloaded with the author's approval into `D:\Documents\Amazon KDP\Book2\local-model\` (SHA-256):

| file | source | bytes | SHA-256 |
|---|---|---|---|
| llama-b13026-bin-win-cpu-x64.zip | github.com/ggml-org/llama.cpp releases, tag b13026 (6 Dec 2026), MIT | 25,631,053 | 58342c5f68339e88614cb54135bd086c9748c57430d8bbe9f629933d8cae71cc |
| qwen2.5-0.5b-instruct-q8_0.gguf | huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF, Apache-2.0 | 675,710,816 | ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e |
| qwen2.5-0.5b-instruct-q4_k_m.gguf | same | 491,400,032 | 74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db |

Commands (4 threads):

    llama\llama-bench.exe -m <file> -t 4 -p 512 -n 128 -r 5 -o json            -> bench_q4.json, bench_q8.json
    llama\llama-perplexity.exe -m <file> -f corpus8.txt -c 512 -t 4             -> ppl_*.log
    llama\llama-completion.exe -m <file> -p "Hello" -n 4 -c 4096 -t 4 -v -no-cnv -> load_*.txt (lines kept: model, file size, tensor types, cache)
    llama\llama-server.exe -m <file> --host 127.0.0.1 --port 8080 -t 4 -c 4096
    python wb2_8_b_harness.py live http://127.0.0.1:8080/v1 <name> run8_<q>_cache.jsonl
    python wb2_8_b_harness.py live http://127.0.0.1:8080/v1 <name> run8_<q>_nocache.jsonl --no-prompt-cache

corpus8.txt is written by make_corpus8.py (SHA-256 bf980e1f370ddecef84bd91d14baae960a04ab9c024d30091be55639af7f1cfc).
A demonstration on one machine, not a benchmark of the model or the runtime.
