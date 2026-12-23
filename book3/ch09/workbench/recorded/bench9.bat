@echo off
echo start %date% %time% > "D:\Documents\Amazon KDP\Book3\ch9run\bench9.status"
"D:\Documents\Amazon KDP\Book2\local-model\llama\llama-batched-bench.exe" --version > "D:\Documents\Amazon KDP\Book3\ch9run\version.txt" 2>&1
"D:\Documents\Amazon KDP\Book2\local-model\llama\llama-batched-bench.exe" -m "D:\Documents\Amazon KDP\Book2\local-model\qwen2.5-0.5b-instruct-q8_0.gguf" -c 4096 -b 2048 -ub 512 -t 4 -npp 128 -ntg 128 -npl 1,2,4,8,16 --output-format jsonl > "D:\Documents\Amazon KDP\Book3\ch9run\bb_rep1.jsonl" 2> "D:\Documents\Amazon KDP\Book3\ch9run\bb_rep1.log"
"D:\Documents\Amazon KDP\Book2\local-model\llama\llama-batched-bench.exe" -m "D:\Documents\Amazon KDP\Book2\local-model\qwen2.5-0.5b-instruct-q8_0.gguf" -c 4096 -b 2048 -ub 512 -t 4 -npp 128 -ntg 128 -npl 1,2,4,8,16 --output-format jsonl > "D:\Documents\Amazon KDP\Book3\ch9run\bb_rep2.jsonl" 2> "D:\Documents\Amazon KDP\Book3\ch9run\bb_rep2.log"
"D:\Documents\Amazon KDP\Book2\local-model\llama\llama-batched-bench.exe" -m "D:\Documents\Amazon KDP\Book2\local-model\qwen2.5-0.5b-instruct-q8_0.gguf" -c 4096 -b 2048 -ub 512 -t 4 -npp 128 -ntg 128 -npl 1,2,4,8,16 --output-format jsonl > "D:\Documents\Amazon KDP\Book3\ch9run\bb_rep3.jsonl" 2> "D:\Documents\Amazon KDP\Book3\ch9run\bb_rep3.log"
echo done %date% %time% >> "D:\Documents\Amazon KDP\Book3\ch9run\bench9.status"
