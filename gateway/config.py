"""Configuration: backends (vLLM / Ollama / any OpenAI-compatible server) and users with quotas."""
from dataclasses import dataclass, field
import yaml


@dataclass
class Backend:
    name: str
    url: str                      # base URL of an OpenAI-compatible server, or "mock://<latency_ms>"
    models: list
    weight: float = 1.0
    timeout_s: float = 60.0


@dataclass
class User:
    key: str
    name: str
    role: str = "student"         # student | staff | service
    rpm: int = 20                 # requests per minute (token bucket)
    daily_tokens: int = 50_000


@dataclass
class Config:
    backends: list
    users: list
    policy: str = "least_loaded"  # least_loaded | round_robin
    log_prompts: bool = False     # GDPR default: never store prompt or answer text
    fair_share: bool = True       # per-user concurrency cap when the cluster is saturated
    max_inflight_per_user: int = 2
    extra: dict = field(default_factory=dict)


def load(path):
    d = yaml.safe_load(open(path))
    return Config(backends=[Backend(**b) for b in d["backends"]], users=[User(**u) for u in d["users"]],
                  **{k: v for k, v in d.items() if k not in ("backends", "users")})
