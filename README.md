# fugu_router

**Learned LLM router (Fugu base, SFT only)** — pick the best model from a pool with one forward pass, not prompt engineering.

Inspired by Sakana AI's [Fugu technical report](https://arxiv.org/abs/2606.21228). This repo is a minimal, runnable MVP: label workers → train a routing head → dispatch at inference.

> Frozen backbone → query hidden state → **routing head** → worker logits → call the selected LLM.

No autoregressive routing. Latency ≈ one backbone forward + one worker API call.

## How it works

```
                    ┌─────────────────┐
  user query ──────►│ Qwen2.5-7B      │  (frozen, local)
                    │ hidden state    │
                    └────────┬────────┘
                             ▼
                    ┌─────────────────┐
                    │ routing head    │  (trained, ~7 MB)
                    │ softmax → pool  │
                    └────────┬────────┘
                             ▼
              GLM-5.2 │ MiniMax M3 │ Kimi K2.7   (OpenRouter)
```

| Phase | What | Cost |
|-------|------|------|
| **1. Labels** | Run each worker *n* times per task, verify, build soft targets | API calls (dominant) |
| **2. SFT** | Train head (+ optional SVF) with KL loss | Local GPU, minutes |
| **3. Inference** | Route query → dispatch to winner | 1 local forward + 1 API call |

## Quickstart

### 1. Clone & install

```bash
git clone https://github.com/YOUR_USER/fugu_router.git
cd fugu_router
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. API key (OpenRouter)

```bash
cp .env.example .env
# edit .env and paste your key from https://openrouter.ai/keys
set -a && source .env && set +a
```

### 3. Smoke test (3 tasks, ~minutes of API)

```bash
python run_pipeline.py tasks_smoke.jsonl
```

### 4. Full dataset (~101 tasks, hours of API + local training)

```bash
python run_pipeline.py tasks.jsonl
```

Labels are cached in `cache/soft_targets.jsonl`. Re-runs skip label generation.

### 5. Test routing

```bash
# routing only (local, no API)
python router_infer.py

# interactive demo
python test_router.py "Scrivi una funzione Python two_sum..."

# routing + worker response (costs API)
python test_router.py --complete "Implementa is_palindrome(s) in Python"
```

## Configuration

Everything lives in `config.py`:

| Setting | Default | Notes |
|---------|---------|-------|
| `backbone` | `Qwen/Qwen2.5-7B-Instruct` | Downloaded from HuggingFace on first train/infer |
| `worker_models` | GLM-5.2, MiniMax M3, Kimi K2.7 | OpenRouter slugs — **order = logit index** |
| `device` | auto (`cuda` / `mps` / `cpu`) | Set manually if needed |
| `use_svf` | `False` | Set `True` on NVIDIA GPU for Singular-Value Fine-tuning |
| `n_reps` | `4` | Reps per worker when building labels |

Verify model slugs on [openrouter.ai/models](https://openrouter.ai/models) before running.

## Project layout

| File | Role |
|------|------|
| `run_pipeline.py` | Labels (cached) → SFT training |
| `router_infer.py` | `RoutedClient`: route + dispatch |
| `test_router.py` | CLI demo for social / local testing |
| `config.py` | Single source of configuration |
| `tasks.jsonl` | 101 verifiable coding tasks |
| `tasks_smoke.jsonl` | 3 tasks for a cheap first run |
| `Agent.md` | Agent / contributor context (Italian) |

## Cost warning

Label phase: `|tasks| × |workers| × n_reps` API calls.

| Dataset | Calls (n_reps=4, 3 workers) |
|---------|----------------------------|
| `tasks_smoke.jsonl` | 36 |
| `tasks.jsonl` | ~1,212 |

Training the router itself is cheap (head-only, few minutes on Apple Silicon or GPU).

## Requirements

- Python 3.10+
- **Phase 1:** OpenRouter API key
- **Phase 2–3:** ~16 GB RAM (Qwen2.5-7B bf16); Apple Silicon (`mps`) or NVIDIA (`cuda`) recommended

## Safety

`CodingVerifier` runs generated code via `subprocess` for demo only. Use an isolated sandbox in production.

## License

MIT — see [LICENSE](LICENSE).

## Citation

If you build on this work, cite the Fugu paper:

```bibtex
@article{sakana2026fugu,
  title={Sakana Fugu},
  journal={arXiv:2606.21228},
  year={2026}
}
```
