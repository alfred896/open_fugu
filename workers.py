"""Worker del pool: qualsiasi modello dietro un endpoint OpenAI-compatibile.

Funziona con OpenAI, l'API Sakana (OpenAI-compatibile), o un proxy interno.
Per usare provider diversi con un solo endpoint, configura un gateway (es. LiteLLM)
e passa qui gli id modello che il gateway espone.
"""
import os
from typing import Protocol
from openai import OpenAI


class Worker(Protocol):
    name: str
    def run(self, prompt: str) -> str: ...


class OpenAICompatibleWorker:
    def __init__(self, model: str, base_url: str | None = None,
                 api_key_env: str = "OPENAI_API_KEY",
                 temperature: float = 0.7, max_tokens: int = 4096):
        self.name = model
        self.model = model
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise EnvironmentError(
                f"Imposta {api_key_env} (vedi .env.example). "
                f"Es: export {api_key_env}=sk-or-..."
            )
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.temperature = temperature
        self.max_tokens = max_tokens

    def run(self, prompt: str) -> str:
        r = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        return r.choices[0].message.content or ""


def build_workers(cfg) -> list[OpenAICompatibleWorker]:
    return [
        OpenAICompatibleWorker(m, base_url=cfg.worker_base_url,
                               api_key_env=cfg.worker_api_key_env)
        for m in cfg.worker_models
    ]
