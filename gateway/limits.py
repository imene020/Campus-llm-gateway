"""Per-user rate limiting (token bucket), daily token quotas and in-flight caps."""
import time
from collections import defaultdict


class TokenBucket:
    def __init__(self, rate_per_min, clock=time.monotonic):
        self.capacity = float(rate_per_min); self.tokens = float(rate_per_min)
        self.rate = rate_per_min / 60.0; self.clock = clock; self.t = clock()

    def take(self, n=1.0):
        now = self.clock(); self.tokens = min(self.capacity, self.tokens + (now - self.t) * self.rate); self.t = now
        if self.tokens >= n:
            self.tokens -= n
            return True
        return False


class Limits:
    def __init__(self, users, clock=time.monotonic, day=lambda: time.strftime("%Y-%m-%d")):
        self.users = {u.key: u for u in users}
        self.buckets = {u.key: TokenBucket(u.rpm, clock) for u in users}
        self.used = defaultdict(int); self.day = day; self.inflight = defaultdict(int)

    def check(self, key):
        """Return (ok, http_status, reason)."""
        u = self.users.get(key)
        if u is None:
            return False, 401, "unknown API key"
        if self.used[(key, self.day())] >= u.daily_tokens:
            return False, 429, "daily token quota exhausted"
        if not self.buckets[key].take():
            return False, 429, "rate limit: too many requests per minute"
        return True, 200, ""

    def add_usage(self, key, tokens):
        self.used[(key, self.day())] += int(tokens)
