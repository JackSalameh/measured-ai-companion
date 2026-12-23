# Recorded run, Volume III chapter 7 (grounded maintenance reports)

Recorded 16 December 2026 on the author's PC: Intel Core i7-7700HQ @ 2.80 GHz (4 cores, 8 threads),
16 GB memory, Windows 10 (build 19045), no GPU. Commands run through MATLAB `system()`; Python 3.15.2.

Runtime and model are the Volume II chapter 8 downloads (see that chapter's PROVENANCE.md), re-hashed on
16 December 2026:

| file | bytes | SHA-256 |
|---|---|---|
| qwen2.5-0.5b-instruct-q8_0.gguf (Qwen/Qwen2.5-0.5B-Instruct-GGUF, Apache-2.0) | 675,710,816 | ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e |
| llama-server.exe, llama.cpp build 13026 (commit 4f96610ea), MIT | | from llama-b13026-bin-win-cpu-x64.zip, SHA-256 58342c5f... |

Commands (4 threads):

    llama\llama-server.exe -m qwen2.5-0.5b-instruct-q8_0.gguf --host 127.0.0.1 --port 8080 -t 4 -c 4096
    python run_reports7.py http://127.0.0.1:8080 facts7.json out      -> out/reports.jsonl

run_reports7.py: 20 runs in "free" mode and 20 in "slots" mode, temperature 0.7, top-p 0.95,
seeds 7300 + run, at most 320 generated tokens, Qwen chat template. facts7.json is
expected/facts7.json of this workbench.

| file | SHA-256 |
|---|---|
| reports.jsonl (40 lines, 42,911 bytes) | 2af73810d3324a02db7a5cc36b117b0b3d583b9c86e1efd36ba44c998846eb0b |

The server log reports 21.8 to 24.5 generated tokens per second on this machine. A rerun with the same
seeds may not reproduce the text exactly (thread scheduling and runtime version can change sampling);
the chapter's numbers are the checks of this recorded file, made by wb3_7_c_report_check.py.
