import asyncio
import httpx
import pytest
from gateway.app import create_app
from gateway.config import Config, Backend, User, load
from gateway.limits import TokenBucket, Limits
from gateway.router import Router

M = "m"


def make(**kw):
    bs = kw.pop("backends", [Backend("a", "mock://1", [M]), Backend("b", "mock://1", [M])])
    users = kw.pop("users", [User("sk-s", "student", rpm=5, daily_tokens=200), User("sk-t", "teacher", role="staff", rpm=100)])
    return create_app(Config(backends=bs, users=users, **kw))


async def post(app, key, **payload):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gw") as c:
        body = {"model": M, "max_tokens": 16, "messages": [{"role": "user", "content": "bonjour"}], **payload}
        return await c.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"}, json=body)


def run(coro):
    return asyncio.run(coro)


def test_openai_compatible_response_and_no_prompt_logging():
    app = make()
    r = run(post(app, "sk-s"))
    assert r.status_code == 200 and r.json()["choices"][0]["message"]["role"] == "assistant"
    assert "messages" not in app.state.audit[0]          # GDPR default


def test_unknown_key_rejected():
    assert run(post(make(), "nope")).status_code == 401


def test_rate_limit_and_daily_quota():
    app = make()
    codes = [run(post(app, "sk-s")).status_code for _ in range(7)]
    assert codes[:5] == [200] * 5 and 429 in codes[5:]
    app2 = make(users=[User("q", "q", rpm=100, daily_tokens=40)])
    codes = [run(post(app2, "q", max_tokens=16)).status_code for _ in range(4)]
    assert codes[0] == 200 and codes[-1] == 429


def test_failover_to_healthy_backend():
    app = make(backends=[Backend("bad", "mock://1?fail=1.0", [M]), Backend("good", "mock://1", [M])], policy="round_robin")
    assert all(run(post(app, "sk-t")).status_code == 200 for _ in range(5))


def test_token_bucket_refills():
    t = [0.0]
    b = TokenBucket(60, clock=lambda: t[0])
    assert all(b.take() for _ in range(60)) and not b.take()
    t[0] += 1.0
    assert b.take()


def test_least_loaded_prefers_idle_backend():
    r = Router([Backend("a", "mock://1", [M]), Backend("b", "mock://1", [M])])
    r.states[0].inflight = 3
    assert r.pick(M).b.name == "b"


def test_example_config_loads():
    c = load("config.example.yaml")
    assert len(c.backends) == 3 and c.log_prompts is False
