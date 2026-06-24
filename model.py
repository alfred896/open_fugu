"""Architettura del router (Fugu base).

- Backbone: LLM pre-addestrato, COMPLETAMENTE congelato tranne le scale SVF.
- SVFLinear: Singular-Value Fine-tuning (Transformer^2). Decompone W = U·diag(S)·Vh,
  congela U,S,Vh e allena solo un vettore di scale z (init=1). Parametri allenabili
  pochissimi. Forma fattorizzata per non materializzare W ad ogni forward.
- Head di selezione: piccola MLP che, da un hidden state, produce L logit (uno per worker).
  Decisione su un solo forward, niente decoding autoregressivo -> latenza ~ una call diretta.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


class SVFLinear(nn.Module):
    def __init__(self, linear: nn.Linear):
        super().__init__()
        W = linear.weight.data.float()                 # SVD in float32 per stabilità
        U, S, Vh = torch.linalg.svd(W, full_matrices=False)   # U:[out,k] S:[k] Vh:[k,in]
        self.register_buffer("U", U)
        self.register_buffer("S", S)
        self.register_buffer("Vh", Vh)
        self.has_bias = linear.bias is not None
        if self.has_bias:
            self.register_buffer("bias_f", linear.bias.data.float())
        self.z = nn.Parameter(torch.ones_like(S))      # unico parametro allenabile

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        t = F.linear(x, self.Vh)            # x @ Vh^T            -> [..., k]
        t = t * (self.S * self.z)           # scala i valori singolari
        y = F.linear(t, self.U)             # t @ U^T             -> [..., out]
        if self.has_bias:
            y = y + self.bias_f
        return y.to(dt)


def inject_svf(backbone, target_modules, layers) -> int:
    n = backbone.config.num_hidden_layers
    want = {l % n for l in layers}
    replaced = 0
    for name, module in list(backbone.named_modules()):
        parts = name.split(".")
        if parts[-1] in target_modules and "layers" in parts and isinstance(module, nn.Linear):
            li = int(parts[parts.index("layers") + 1])
            if li in want:
                parent = backbone.get_submodule(".".join(parts[:-1]))
                setattr(parent, parts[-1], SVFLinear(module))
                replaced += 1
    return replaced


class FuguRouter(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok = AutoTokenizer.from_pretrained(cfg.backbone)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dtype = torch.bfloat16 if cfg.device in ("cuda", "mps") else torch.float32
        self.backbone = AutoModelForCausalLM.from_pretrained(
            cfg.backbone, torch_dtype=dtype, output_hidden_states=True).to(cfg.device)

        if cfg.use_svf:
            n = inject_svf(self.backbone, cfg.svf_target_modules, cfg.svf_layers)
            print(f"[SVF] sostituiti {n} moduli lineari")

        # congela tutto il backbone tranne le scale SVF (nomi che finiscono in '.z')
        for name, p in self.backbone.named_parameters():
            p.requires_grad = name.endswith(".z")

        d = self.backbone.config.hidden_size
        K = len(cfg.worker_models)
        self.head = nn.Sequential(
            nn.Linear(d, cfg.head_hidden), nn.GELU(),
            nn.Linear(cfg.head_hidden, K),
        ).to(cfg.device).float()

    def routing_logits(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        h = out.hidden_states[-1]                       # [B, T, d]
        idx = attention_mask.sum(1) - 1                 # ultimo token reale (right-pad)
        h_last = h[torch.arange(h.size(0)), idx]        # [B, d]
        return self.head(h_last.float())                # [B, K]

    def trainable_parameters(self):
        svf = [p for _, p in self.backbone.named_parameters() if p.requires_grad]
        return list(self.head.parameters()), svf
