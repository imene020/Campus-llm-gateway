# campus-llm-gateway

**One OpenAI-compatible entry point for a university's self-hosted language models.**

A university that runs its own LLMs, for data sovereignty and GDPR, usually ends up with several model servers (vLLM on GPUs, Ollama on a CPU box) and thousands of possible users. People need one URL and one API key. The IT team needs quotas, fair sharing, failover, monitoring, and logs that record usage **without storing anyone's conversations**. This gateway sits in front of the servers and provides that.

```
students / staff / apps ──►  campus-llm-gateway  ──►  vLLM (GPU A) · vLLM (GPU B) · Ollama (CPU)
   (any OpenAI client)       keys · quotas · fair share · routing · failover · /metrics
```

## Features
- **OpenAI-compatible API**: `/v1/chat/completions` and `/v1/models`, so any OpenAI SDK, LibreChat or Open WebUI works by changing the base URL.
- **Per-user API keys and roles** (student / staff / service), a **token-bucket rate limit** per minute and a **daily token quota**.
- **Fair sharing**: a cap on parallel requests per user, so one script cannot starve a whole class.
- **Routing**: least-loaded (weighted by GPU capacity) or round-robin, with **health tracking** (a failing backend is benched for a cooldown) and **automatic retry on another backend**.
- **Monitoring**: Prometheus `/metrics` (requests, rejections, failovers, per-backend in-flight/errors/health, p95 latency per model) and a staff-only `/admin/usage` view.
- **GDPR by default**: the audit log stores user, model, backend, token counts and latency, never prompts or answers (`log_prompts: false`).
- **Deployment**: Dockerfile, a docker-compose with two vLLM servers, Ollama and Prometheus, and Kubernetes manifests (API keys in a Secret, readiness probe, resource limits).

## Benchmark (`python bench/run_bench.py`, in-process, with simulated GPU servers whose latency grows with load)

| scenario | setting | result |
|---|---|---|
| 3 GPUs, one 3× slower, 300 requests in 4 s | round-robin | p95 **8.2 s** (slow GPU gets a third of the traffic) |
| | **least-loaded** | p95 **4.0 s** (slow GPU gets 63 of 300 requests) |
| 1 of 3 backends down | no retry, no health check | **66.5%** success |
| | health check only | 98% |
| | **health check + retry** | **100%** |
| a script sends 120 requests at once while 10 students send 40 | no per-user cap | students' p95 **2.9 s** |
| | **cap of 2 in flight per user** | students' p95 **0.36 s**; the script gets HTTP 429 and must slow down |
| gateway overhead | — | **0.7 ms** median per request |

![benchmark](results/bench.png)

## Run
```bash
pip install -e ".[bench]"
pytest -q                                  # 7 tests
python bench/run_bench.py                  # writes results/
GATEWAY_CONFIG=config.example.yaml python -m gateway   # serves on :8080
curl localhost:8080/v1/chat/completions -H "Authorization: Bearer sk-student-demo" \
     -d '{"model":"qwen2.5-0.5b-instruct","messages":[{"role":"user","content":"Bonjour"}]}'
```
With real servers: `docker compose -f deploy/docker-compose.yml up` (needs two NVIDIA GPUs for the vLLM services).

## Limitations / next steps
- No streaming (SSE) yet. Next: streaming, token-accurate quotas from the tokenizer, SSO (Shibboleth/eduGAIN) instead of static keys, and a comparison with LiteLLM / Bifrost on the same benchmark.
- The benchmark uses simulated servers. The next step is the same tests against real vLLM instances with GPU utilisation from DCGM.
