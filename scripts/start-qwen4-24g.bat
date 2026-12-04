@echo off
title Qwen4-35B-A3B UD-IQ4_XS - llama.cpp server (24GB GPU)
cd /d "C:\Users\chenhua\Desktop\qwen4-35b-a3b-5090\runtime\bin"
llama-server.exe ^
  -m "D:\models\Qwen4-35B-A3B-GGUF\UD-IQ4_XS\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" ^
  -ngl 999 -fa on --jinja -c 32768 ^
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU ^
  --cache-type-k q8_0 --cache-type-v q8_0 ^
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 ^
  --spec-type draft-mtp --spec-draft-n-max 1 ^
  --host 127.0.0.1 --port 8082
pause
