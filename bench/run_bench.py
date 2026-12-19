"""Load tests on simulated GPU backends (in-process, no network): routing policy, failover, fairness.
Writes results/bench.json and results/bench.png."""
import asyncio, json, os, random, statistics, time
import httpx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gateway.app import create_app
from gateway.config import Config, Backend, User

MODEL = "qwen2.5-7b-instruct"


def cfg(backends, users, **kw):
    return Config(backends=backends, users=users, **kw)


async def fire(app, jobs, max_tokens=64):
    """jobs: list of (start_delay_s, api_key). Returns list of (key, status, latency_s)."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://gw") as c:
        async def one(delay, key):
            await asyncio.sleep(delay); t0 = time.monotonic()
            r = await c.post("/v1/chat/completions", headers={"Authorization": f"Bearer {key}"},
                             json={"model": MODEL, "max_tokens": max_tokens, "messages": [{"role": "user", "content": "explique le théorème de Bayes"}]})
            return key, r.status_code, time.monotonic() - t0
        return await asyncio.gather(*[one(d, k) for d, k in jobs])


def pct(v, q):
    v = sorted(v); return v[int(q * (len(v) - 1))] if v else float("nan")


async def routing(policy):
    random.seed(0)
    bs = [Backend("gpu-a", "mock://120", [MODEL]), Backend("gpu-b", "mock://120", [MODEL]), Backend("old-gpu", "mock://360", [MODEL])]
    users = [User(f"k{i}", f"u{i}", rpm=10_000, daily_tokens=10**9) for i in range(40)]
    app = create_app(cfg(bs, users, policy=policy, fair_share=False))
    rng = random.Random(1)
    jobs = [(rng.uniform(0, 4.0), f"k{i % 40}") for i in range(300)]
    res = await fire(app, jobs)
    lat = [l for _, s, l in res if s == 200]
    served = {s.b.name: s.served for s in app.state.router.states}
    return {"p50_ms": round(pct(lat, .5) * 1000), "p95_ms": round(pct(lat, .95) * 1000), "ok": len(lat), "served": served}


async def failover(max_attempts, cooldown=10.0):
    random.seed(0)
    import gateway.router as R
    orig = R.route

    async def limited(router, payload, client, max_attempts_=max_attempts):
        return await orig(router, payload, client, max_attempts=max_attempts_)
    R.route = limited
    import gateway.app as A
    A.route = limited
    bs = [Backend("gpu-a", "mock://60", [MODEL]), Backend("gpu-b", "mock://60?fail=1.0", [MODEL]), Backend("gpu-c", "mock://60", [MODEL])]
    users = [User("k", "u", rpm=10_000, daily_tokens=10**9)]
    app = create_app(cfg(bs, users, policy="round_robin", fair_share=False, extra={"cooldown_s": cooldown}))
    rng = random.Random(2)
    res = await fire(app, [(rng.uniform(0, 2.0), "k") for _ in range(200)])
    R.route = orig; A.route = orig
    ok = sum(s == 200 for _, s, _ in res)
    return {"success_rate": round(ok / len(res), 3), "errors_on_bad_backend": app.state.router.states[1].errors}


async def fairness(fair):
    random.seed(0)
    bs = [Backend("gpu-a", "mock://150", [MODEL]), Backend("gpu-b", "mock://150", [MODEL])]
    users = [User("heavy", "script-user", rpm=10_000, daily_tokens=10**9)] + \
            [User(f"s{i}", f"student{i}", rpm=10_000, daily_tokens=10**9) for i in range(10)]
    app = create_app(cfg(bs, users, policy="least_loaded", fair_share=fair, max_inflight_per_user=2))
    rng = random.Random(3)
    jobs = [(rng.uniform(0, 1.0), "heavy") for _ in range(120)] + [(rng.uniform(0, 3.0), f"s{i % 10}") for i in range(40)]
    res = await fire(app, jobs)
    light = [l for k, s, l in res if k != "heavy" and s == 200]
    heavy_ok = sum(1 for k, s, _ in res if k == "heavy" and s == 200)
    heavy_429 = sum(1 for k, s, _ in res if k == "heavy" and s == 429)
    light_429 = sum(1 for k, s, _ in res if k != "heavy" and s == 429)
    return {"students_p50_ms": round(pct(light, .5) * 1000), "students_p95_ms": round(pct(light, .95) * 1000),
            "students_rejected": light_429, "script_served": heavy_ok, "script_told_to_slow_down_429": heavy_429}


async def overhead():
    bs = [Backend("gpu-a", "mock://0", [MODEL])]
    app = create_app(cfg(bs, [User("k", "u", rpm=10_000, daily_tokens=10**9)], fair_share=False))
    res = await fire(app, [(i * 0.002, "k") for i in range(300)], max_tokens=1)
    return {"gateway_overhead_p50_ms": round(statistics.median([l for _, _, l in res]) * 1000, 2)}


async def main():
    os.makedirs("results", exist_ok=True)
    out = {"routing": {p: await routing(p) for p in ["round_robin", "least_loaded"]},
           "failover": {"no retry, no health check": await failover(1, 0.0), "health check only": await failover(1), "health check + retry": await failover(3)},
           "fairness": {"no per-user cap": await fairness(False), "per-user cap (2 in flight)": await fairness(True)},
           "overhead": await overhead()}
    json.dump(out, open("results/bench.json", "w"), indent=2); print(json.dumps(out, indent=1))
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    r = out["routing"]; ax[0].bar(["round robin", "least loaded"], [r["round_robin"]["p95_ms"], r["least_loaded"]["p95_ms"]], color=["#c0392b", "#117a65"])
    ax[0].set_title("p95 latency, 1 slow GPU of 3 (ms)", fontsize=9)
    f = out["failover"]; ax[1].bar([k.replace(", ", ",\n") for k in f], [v["success_rate"] for v in f.values()], color=["#c0392b", "#e67e22", "#117a65"]); ax[1].set_ylim(0, 1.05)
    ax[1].set_title("success rate, 1 of 3 backends down", fontsize=9)
    fa = out["fairness"]; ax[2].bar(list(fa), [v["students_p95_ms"] for v in fa.values()], color=["#c0392b", "#117a65"])
    ax[2].set_title("students' p95 latency while a script floods (ms)", fontsize=9)
    for a in ax:
        a.tick_params(axis="x", labelsize=8)
    fig.tight_layout(); fig.savefig("results/bench.png", dpi=150)


if __name__ == "__main__":
    asyncio.run(main())
