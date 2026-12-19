"""FastAPI app: OpenAI-compatible /v1/chat/completions and /v1/models, Prometheus /metrics,
per-user quotas, failover routing, and GDPR-friendly logging (counts only, no prompt text)."""
import json
import time
from collections import Counter, defaultdict
import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import PlainTextResponse
from .config import Config
from .limits import Limits
from .router import Router, route


def create_app(cfg: Config):
    app = FastAPI(title="campus-llm-gateway")
    limits = Limits(cfg.users); router = Router(cfg.backends, cfg.policy, cooldown_s=cfg.extra.get("cooldown_s", 10.0))
    metrics = Counter(); lat = defaultdict(list); audit = []
    client = httpx.AsyncClient()
    app.state.router, app.state.limits, app.state.audit = router, limits, audit

    def key_of(auth):
        return (auth or "").removeprefix("Bearer ").strip()

    @app.get("/v1/models")
    async def models(authorization: str = Header(None)):
        if key_of(authorization) not in limits.users:
            raise HTTPException(401, "unknown API key")
        names = sorted({m for b in cfg.backends for m in b.models})
        return {"object": "list", "data": [{"id": m, "object": "model"} for m in names]}

    @app.post("/v1/chat/completions")
    async def chat(req: Request, authorization: str = Header(None)):
        key = key_of(authorization)
        ok, status, reason = limits.check(key)
        if not ok:
            metrics[f"rejected_{status}"] += 1
            raise HTTPException(status, reason)
        if cfg.fair_share and limits.inflight[key] >= cfg.max_inflight_per_user:
            metrics["rejected_429"] += 1
            raise HTTPException(429, "too many parallel requests for this user")
        payload = await req.json()
        if payload.get("stream"):
            raise HTTPException(400, "streaming not supported by this demo gateway")
        limits.inflight[key] += 1; t0 = time.monotonic()
        try:
            out, backend, attempts = await route(router, payload, client)
        except RuntimeError:
            metrics["upstream_failures"] += 1
            raise HTTPException(502, "no backend available")
        finally:
            limits.inflight[key] -= 1
        dt = time.monotonic() - t0
        tokens = out.get("usage", {}).get("total_tokens", 0)
        limits.add_usage(key, tokens)
        metrics["requests_ok"] += 1; metrics[f"backend_{backend}"] += 1; metrics["failovers"] += attempts - 1
        lat[payload["model"]].append(dt)
        u = limits.users[key]
        rec = {"t": round(time.time()), "user": u.name, "role": u.role, "model": payload["model"],
               "backend": backend, "tokens": tokens, "latency_ms": round(dt * 1000)}
        if cfg.log_prompts:
            rec["messages"] = payload.get("messages")
        audit.append(rec)
        return out

    @app.get("/metrics", response_class=PlainTextResponse)
    async def prom():
        lines = [f"gateway_{k} {v}" for k, v in sorted(metrics.items())]
        for s in router.states:
            lines += [f'gateway_backend_inflight{{backend="{s.b.name}"}} {s.inflight}',
                      f'gateway_backend_errors{{backend="{s.b.name}"}} {s.errors}',
                      f'gateway_backend_healthy{{backend="{s.b.name}"}} {int(s.healthy)}']
        for m, v in lat.items():
            if v:
                q = sorted(v); lines.append(f'gateway_latency_p95_seconds{{model="{m}"}} {q[int(0.95 * (len(q) - 1))]:.4f}')
        return "\n".join(lines) + "\n"

    @app.get("/admin/usage")
    async def usage(authorization: str = Header(None)):
        k = key_of(authorization)
        if limits.users.get(k) is None or limits.users[k].role != "staff":
            raise HTTPException(403, "staff only")
        per = defaultdict(int)
        for r in audit:
            per[r["user"]] += r["tokens"]
        return {"tokens_by_user": per, "requests": len(audit)}

    return app
