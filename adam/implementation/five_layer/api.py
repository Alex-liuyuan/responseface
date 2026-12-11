"""Connect the five-layer runtime to the existing, budgeted Qwen gateway."""
from urllib.parse import urlsplit, urlunsplit

from dotenv import dotenv_values

from budgeted.client import BudgetedClient
from core.client import ModelConfig
from experiments.multiround_advantage_20261111.counter import MODEL, create_counter
from five_layer.backend import FrozenBackend
from five_layer.runtime import Runtime


def load_gateway(env_path):
    settings = dotenv_values(env_path)
    endpoint = (settings.get("BASE_URL") or "").strip()
    key = (settings.get("API_KEY") or "").strip()
    if not endpoint or not key:
        raise ValueError("Qwen gateway configuration requires BASE_URL and API_KEY")
    try:
        url = urlsplit(endpoint)
        if (url.scheme not in {"http", "https"} or not url.hostname or url.username or url.password
                or url.query or url.fragment):
            raise ValueError
    except ValueError:
        raise ValueError("Invalid Qwen BASE_URL") from None
    path = url.path.rstrip("/").removesuffix("/chat/completions")
    return ModelConfig(urlunsplit((url.scheme, url.netloc, path, "", "")), key, model=MODEL, timeout=45)


def create_runtime(env_path, ledger_path, *, token_limit, max_steps):
    config = load_gateway(env_path)
    client = BudgetedClient(config, ledger_path, token_limit, prompt_counter=create_counter(config.model))
    return Runtime(FrozenBackend(client, token_limit), max_steps=max_steps)
