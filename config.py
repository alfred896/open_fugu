"""Configurazione centrale dell'MVP del router appreso (Fugu base, solo SFT).

Pool: i tre open-weight di giugno 2026 (GLM-5.2, MiniMax M3, Kimi K2.7 Code)
dietro un unico endpoint OpenAI-compatibile via OpenRouter.
NB: gli slug dei modelli nuovi cambiano spesso -> verifica su https://openrouter.ai/models
"""
from dataclasses import dataclass, field


def _default_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except ImportError:
        pass
    return "cpu"


@dataclass
class RouterConfig:
    # --- backbone dell'orchestratore (un LLM pre-addestrato, NON si addestra da zero) ---
    backbone: str = "Qwen/Qwen2.5-7B-Instruct"

    # --- pool di worker: slug OpenRouter. L'ORDINE definisce l'indice nei logit della head.
    worker_models: list = field(default_factory=lambda: [
        "z-ai/glm-5.2",               # coding/terminal/reasoning piu' forti, ma token-hungry
        "minimax/minimax-m3",         # multimodale, web/long-horizon, il piu' economico
        "moonshotai/kimi-k2.7-code",  # coding/esecuzione, orchestrazione multi-agente
    ])
    worker_base_url: str = "https://openrouter.ai/api/v1"
    worker_api_key_env: str = "OPENROUTER_API_KEY"

    # --- costo output $/1M token, stesso ordine di worker_models (per reward cost-aware) ---
    worker_costs: list = field(default_factory=lambda: [4.40, 1.20, 4.00])
    # peso del termine di costo nel reward: 0.0 = solo correttezza (come nel paper).
    # Alza (es. 0.3-0.7) per spingere il router verso i modelli economici a parita' di qualita'.
    cost_weight: float = 0.0

    # --- costruzione delle label (fase costosa: gira i worker N volte per task) ---
    n_reps: int = 4            # n: ripetizioni per worker per task (alza a 8 quando stabilizzi)
    temperature: float = 0.2   # tau della softmax sui reward (eq. 1 del paper)

    # --- head di selezione (parallela alla LM head) ---
    head_hidden: int = 512

    # --- Singular-Value Fine-tuning (stile Transformer^2) ---
    use_svf: bool = False      # True su CUDA; su Mac MPS parti head-only
    svf_target_modules: tuple = ("q_proj", "v_proj")
    svf_layers: tuple = (-1, -2, -3, -4)     # ultimi 4 layer (indici negativi ammessi)

    # --- training ---
    lr_head: float = 1e-3
    lr_svf: float = 1e-2
    epochs: int = 5
    batch_size: int = 2
    max_len: int = 2048
    device: str = field(default_factory=_default_device)  # cuda | mps | cpu

    # --- IO ---
    cache_dir: str = "cache"
    scores_path: str = "cache/soft_targets.jsonl"
    ckpt_path: str = "cache/router_head.pt"
