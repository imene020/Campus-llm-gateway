"""Backend selection with health tracking, failover and two policies (least-loaded, round-robin)."""
import asyncio
import itertools
import random
import time
import httpx


class BackendState:
    def __init__(self, b):
        self.b = b; self.inflight = 0; self.fail_until = 0.0; self.errors = 0; self.served = 0
        self.lat = []

    @property
    def healthy(self):
        return time.monotonic() >= self.fail_until


class Router:
    def __init__(self, backends, policy="least_loaded", cooldown_s=10.0, rng=None):
        self.states = [BackendState(b) for b in backends]; self.policy = policy
        self.cooldown = cooldown_s; self._rr = itertools.count(); self.rng = rng or random.Random(0)

    def candidates(self, model):
        c = [s for s in self.states if model in s.b.models]
        h = [s for s in c if s.healthy]
        return h or c   # if all are marked down, still try them

    def pick(self, model, exclude=()):
        c = [s for s in self.candidates(model) if s not in exclude]
        if not c:
            return None
        if self.policy == "round_robin":
            return c[next(self._rr) % len(c)]
        # least loaded, normalised by weight; random tie-break
        m = min(s.inflight / s.b.weight for s in c)
        return self.rng.choice([s for s in c if s.inflight / s.b.weight == m])

    def mark_failure(self, s):
        s.errors += 1; s.fail_until = time.monotonic() + self.cooldown


async def call_backend(state, payload, client: httpx.AsyncClient):
    """Forward a chat-completion request. mock://<ms>[?fail=<p>] backends simulate latency/failure."""
    url = state.b.url
    if url.startswith("mock://"):
        spec = url[7:]; ms, _, q = spec.partition("?")
        fail = float(q.split("=")[1]) if q.startswith("fail=") else 0.0
        n_out = int(payload.get("max_tokens") or 64)
        # latency grows with concurrent load on this backend (a GPU serving several requests)
        await asyncio.sleep(float(ms) / 1000 * (1 + 0.35 * max(state.inflight - 1, 0)) * n_out / 64)
        if random.random() < fail:
            raise httpx.ConnectError("mock backend failure")
        text = "OK " * min(n_out, 8)
        prompt_tokens = sum(len(m.get("content", "").split()) for m in payload.get("messages", []))
        return {"id": "mock", "object": "chat.completion", "model": payload.get("model"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text.strip()}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": n_out, "total_tokens": prompt_tokens + n_out}}
    r = await client.post(url.rstrip("/") + "/v1/chat/completions", json=payload, timeout=state.b.timeout_s)
    r.raise_for_status()
    return r.json()


async def route(router, payload, client, max_attempts=3):
    """Try up to max_attempts different backends; returns (response, backend_name, attempts)."""
    tried = []
    for attempt in range(1, max_attempts + 1):
        s = router.pick(payload["model"], exclude=tried)
        if s is None:
            break
        tried.append(s); s.inflight += 1; t0 = time.monotonic()
        try:
            out = await call_backend(s, payload, client)
            s.served += 1; s.lat.append(time.monotonic() - t0)
            return out, s.b.name, attempt
        except (httpx.HTTPError, asyncio.TimeoutError):
            router.mark_failure(s)
        finally:
            s.inflight -= 1
    raise RuntimeError("all backends failed")
