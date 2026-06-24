"""Training SFT del router (fase 2).

Loss: D_KL( p_i || pi_theta(.|q_i) )   (eq. 2 del paper)
  p_i        = soft target sui worker (dai reward misurati)
  pi_theta   = softmax sui logit della head, dato l'hidden state di q_i
Allena SOLO: head di selezione + scale SVF (z). Il resto del backbone è congelato.
"""
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from data import RouterDataset, make_collate


def train(router, tasks, scores, cfg):
    ds = RouterDataset(tasks, scores, router.tok, cfg.max_len)
    dl = DataLoader(ds, batch_size=cfg.batch_size, shuffle=True,
                    collate_fn=make_collate(router.tok.pad_token_id))

    head_params, svf_params = router.trainable_parameters()
    groups = [{"params": head_params, "lr": cfg.lr_head}]
    if svf_params:
        groups.append({"params": svf_params, "lr": cfg.lr_svf})
    opt = torch.optim.AdamW(groups)

    n_head = sum(p.numel() for p in head_params)
    n_svf = sum(p.numel() for p in svf_params)
    print(f"[train] parametri allenabili: head={n_head:,} | svf={n_svf:,}")

    router.train()
    for epoch in range(cfg.epochs):
        running = 0.0
        for input_ids, attn, target in dl:
            input_ids = input_ids.to(cfg.device)
            attn = attn.to(cfg.device)
            target = target.to(cfg.device)

            logits = router.routing_logits(input_ids, attn)   # [B, K]
            log_q = F.log_softmax(logits, dim=-1)
            loss = F.kl_div(log_q, target, reduction="batchmean")

            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item()

        print(f"epoch {epoch+1}/{cfg.epochs}  KL={running/len(dl):.4f}")

    torch.save({
        "head": router.head.state_dict(),
        "svf": {n: p.detach().cpu() for n, p in router.backbone.named_parameters()
                if p.requires_grad},
        "worker_models": cfg.worker_models,
    }, cfg.ckpt_path)
    print(f"[train] checkpoint salvato in {cfg.ckpt_path}")
