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
## Evaluations

* agentic - Results: 34/60 correct (56.7%) [44.1%, 68.4%]
* aime2026 - Results: 25/28 correct (89.3%) [72.8%, 96.3%]
* classeval - Results: 86/99 correct (86.9%) [78.8%, 92.2%]
* gpqa - Results: 371/442 correct (83.9%) [80.2%, 87.1%]
* humaneval - Results: 157/164 correct (95.7%) [91.5%, 97.9%]

## Code generation

* corvette
* diorama
* car engine 
* namespace-watcher
* mario-kart
* pagoda
* voxel