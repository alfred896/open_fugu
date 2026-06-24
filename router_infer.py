"""Inference: dato un query, la head sceglie il worker e si dispaccia la chiamata.

Questa è la primitiva da agganciare all'editor: una sola decisione veloce
(un forward del backbone), poi la generazione vera la fa il worker selezionato.
"""
import sys
import torch
import torch.nn.functional as F

from config import RouterConfig
from model import FuguRouter
from workers import build_workers


class RoutedClient:
    def __init__(self, cfg: RouterConfig):
        self.cfg = cfg
        self.router = FuguRouter(cfg)
        ckpt = torch.load(cfg.ckpt_path, map_location=cfg.device)
        self.router.head.load_state_dict(ckpt["head"])
        svf = ckpt.get("svf", {})
        own = dict(self.router.backbone.named_parameters())
        for name, val in svf.items():
            own[name].data.copy_(val.to(cfg.device))
        self.router.eval()
        self.workers = build_workers(cfg)

    @torch.no_grad()
    def route(self, query: str):
        enc = self.router.tok(query, truncation=True, max_length=self.cfg.max_len,
                              return_tensors="pt").to(self.cfg.device)
        logits = self.router.routing_logits(enc["input_ids"], enc["attention_mask"])
        probs = F.softmax(logits, dim=-1)[0]
        j = int(probs.argmax())
        return j, self.cfg.worker_models[j], probs.tolist()

    def complete(self, query: str):
        j, name, probs = self.route(query)
        answer = self.workers[j].run(query)
        return {"worker": name, "probs": probs, "answer": answer}


if __name__ == "__main__":
    client = RoutedClient(RouterConfig())
    q = "Refactor this function to be O(n) and add type hints:\n\ndef f(a):\n    ..."
    try:
        out = client.route(q)
        print("worker scelto:", out[1], "| distribuzione:", [round(p, 3) for p in out[2]])
    except FileNotFoundError:
        print(f"Checkpoint mancante: {RouterConfig().ckpt_path}")
        print("Esegui prima: python run_pipeline.py tasks_smoke.jsonl")
        sys.exit(1)
