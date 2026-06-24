"""Pipeline end-to-end dell'MVP: build label (1 volta) -> training SFT.

Uso:
    cp .env.example .env                 # OPENROUTER_API_KEY
    set -a && source .env && set +a
    python run_pipeline.py tasks_smoke.jsonl   # smoke (3 task)
    python run_pipeline.py tasks.jsonl         # dataset completo

La fase di build-label è cache-ata su cfg.scores_path: alle run successive
viene saltata (riusa le label già calcolate).
"""
import os
import sys

from config import RouterConfig
from schema import read_tasks, read_scores
from workers import build_workers
from verifier import CodingVerifier
from rewards import build_soft_targets
from model import FuguRouter
from train import train


def main(tasks_path: str):
    cfg = RouterConfig()
    os.makedirs(cfg.cache_dir, exist_ok=True)
    tasks = read_tasks(tasks_path)
    print(f"[pipeline] {len(tasks)} task caricati")

    # --- fase 1: label di routing (cache su disco) ---
    if os.path.exists(cfg.scores_path):
        scores = read_scores(cfg.scores_path)
        print(f"[pipeline] label riusate dalla cache: {len(scores)}")
    else:
        workers = build_workers(cfg)
        verifier = CodingVerifier()
        print("[pipeline] genero label (gira i worker: fase costosa)...")
        scores = build_soft_targets(tasks, workers, verifier,
                                    n_reps=cfg.n_reps, tau=cfg.temperature,
                                    cache_path=cfg.scores_path,
                                    costs=cfg.worker_costs, cost_weight=cfg.cost_weight)

    # --- fase 2: training SFT del router ---
    router = FuguRouter(cfg)
    train(router, tasks, scores, cfg)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tasks.jsonl")
