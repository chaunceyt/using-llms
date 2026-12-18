# LLM testing

The context of this folder is derived from a couple of tools generated using a LLM locally.

* [llm-eval](https://github.com/chaunceyt/llm-eval)
* [harness](https://github.com/chaunceyt/harness)


# Evals

* agentic - Results: 34/60 correct (56.7%) [44.1%, 68.4%]
* aime2026 - Results: 25/28 correct (89.3%) [72.8%, 96.3%]
* classeval - Results: 86/99 correct (86.9%) [78.8%, 92.2%]
* gpqa - Results: 371/442 correct (83.9%) [80.2%, 87.1%]
* humaneval - Results: 157/164 correct (95.7%) [91.5%, 97.9%]

# LLM debate

Using the harness, we performed a competition 

```bash
harness --provider openai --model local-llm \
 	--endpoint http://192.168.4.24:9993/v1  \
 	--compete-model local-llm  \
 	--compete-endpoint http://192.168.4.24:8899/v1 \
 	--compete debate-remote-work.json  \
 	--judge --judge-provider openai \
 	--judge-endpoint http://192.168.4.24:9999/v1 \
 	--store :memory:
```
LLM used
* port 9993 = Qwen4-35B-A3B-BF16 (primary)
* port 8899 = Qwen3.8-27B (compete)
* port 9999 = DeepSeek-V4-Flash (judge)


```bash
45817 s000  S+   528:42.04 llama-server --model /Volumes/development3/ggufs/Qwen3.8-27B/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-Q8_K_P.gguf --mmproj /Volumes/development3/ggufs/Qwen3.8-27B/mmproj-Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-BF16.gguf --alias qwen3.8-27b --threads -1 --seed 3407 --prio 3 --repeat-penalty 1.0 --min_p 0.01 --temp 1.0 --top-p 0.95 --top-k 40 --ctx-size 262144 -np 1 --host 192.168.4.24 --port 8899 -ctk q8_0 -ctv q8_0 --n-gpu-layers 99 --split-mode layer -b 2048 -ub 2048 --cache-ram 2048 -ctxcp 2 --cont-batching --no-context-shift --reasoning-budget -1 --chat-template-kwargs {"reasoning_effort":"low"} --metrics --log-file /tmp/qwen3.8-local-llm.gguf.log --log-timestamps --jinja --chat-template-file /Volumes/development3/ggufs/Qwen3.8-27B/chat_template.jinja --path /Users/cthorn/llama-cpp-ui/ --webui-mcp-proxy

45823 s001  S+   488:02.75 llama-server -m /Volumes/development3/ggufs/DeepSeek-V4-Flash/DeepSeek-V4-Flash-0731-UD-Q3_K_XL-00001-of-00004.gguf --model-draft /Volumes/development3/ggufs/DeepSeek-V4-Flash/DeepSeek-V4-Flash-MTP-Q8_0-draft.gguf --chat-template-file /Users/cthorn/llama.cpp/models/templates/deepseek-ai-DeepSeek-V4.jinja --temp 1.0 --top-p 0.95 --top-k 20 --presence-penalty 1.5 --min-p 0.00 --host 192.168.4.24 --port 9999 --flash-attn on --fit-target 1024 --seed 3407 --prio 3 -np 1 --ctx-size 262144 --jinja --fit on -fa on --cache-prompt --metrics --perf -b 4096 -ub 4096 --kv-unified --spec-draft-n-max 2 --spec-type draft-mtp --log-verbosity 4 --split-mode layer --path /Users/cthorn/llama-cpp-ui/

66546 s010  S+   1073:15.92 llama-server --model /Volumes/development4/ggufs/Qwen4/Qwen4-35B-A3B/Qwen4-35B-A3B-BF16-00001-of-00003.gguf --mmproj /Volumes/development4/ggufs/Qwen4/Qwen4-35B-A3B/mmproj-BF16.gguf --mmproj-offload --spec-type draft-mtp --spec-draft-n-max 2 --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --host 192.168.4.24 --port 9993
```

