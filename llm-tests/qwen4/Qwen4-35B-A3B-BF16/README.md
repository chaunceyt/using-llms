# LLM: Qwen4-35B-A3B-BF16

*  https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF

Machine: M3 Ultra 512GB memory
Inference engine: llama.cpp

```bash
llama-server --model /Volumes/development4/ggufs/Qwen4/Qwen4-35B-A3B/Qwen4-35B-A3B-BF16-00001-of-00003.gguf \
    --spec-type draft-mtp \
    --spec-draft-n-max 2 \
    --load-mode mmap \
    --lazy-mode on \
    -ot per_layer_token_embd=CPU \
    --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 \
    --host 192.168.4.24 \
    --port 9993
```


