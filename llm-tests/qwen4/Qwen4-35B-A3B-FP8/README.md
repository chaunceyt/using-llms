# LLM: Qwen/Qwen4-35B-A3B-FP8

* https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8

Machine: DGX Spark 128GB memory
Inference engine: vllm 

```bash
docker run --gpus all \
  --privileged --ipc=host -p 8000:8000 \
  -v $HOME/huggingface:/root/.cache/huggingface \
  -e VLLM_USE_RUST_FRONTEND=0 \
  vllm/vllm-openai:qwen4 Qwen/Qwen4-35B-A3B-FP8 \
  --trust-remote-code \
  --enable-prefix-caching \
  --tensor-parallel-size 1 \
  --max-model-len auto \
  --disable-flashinfer-autotune \
  --attention-config.indexer_kv_dtype fp8 \
  --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.75 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
```

Evaluation tool: [llm-eval](https://github.com/chaunceyt/llm-eval)

## Evaluations

* Humaneval (164 tasks)
* Classeval (100 tasks)
* Agentic SACB (60 tasks)
* GPQA (448 tasks)

## Code generation

* namespace-watcher
* mario-kart
* pagoda
* skylines