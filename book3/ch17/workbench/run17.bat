@echo off
cd /d "D:\Documents\Amazon KDP\Book2\local-model"
for %%Q in (q4_k_m q8_0) do (
  start "" /B llama\llama-server.exe -m qwen2.5-0.5b-instruct-%%Q.gguf --host 127.0.0.1 --port 8080 -t 4 -c 4096 > "D:\Documents\Amazon KDP\Book3\ch17run\srv17_%%Q.log" 2>&1
  cd /d "D:\Documents\Amazon KDP\Book3\ch17run"
  python live17.py http://127.0.0.1:8080 panel_tasks.json local-%%Q qwen2.5-0.5b-instruct-%%Q replay_qwen_%%Q_2026-12-21.jsonl >> run17.log 2>&1
  taskkill /IM llama-server.exe /F >> run17.log 2>&1
  timeout /t 3 /nobreak > nul
  cd /d "D:\Documents\Amazon KDP\Book2\local-model"
)
echo done >> "D:\Documents\Amazon KDP\Book3\ch17run\run17.log"
