# AGENTS.md — fugu_router

> Contesto di progetto per assistenti di coding (Cursor / Claude Code / Codex).
> Leggi questo file prima di proporre modifiche. Lingua: commenti e doc in italiano,
> identificatori e nomi file in inglese.

## Cos'è

`fugu_router` è un **router appreso** (learned router) tra LLM. Data una query,
una piccola "head" addestrata decide **quale modello del pool** chiamare; la
generazione vera la fa il modello selezionato. È la versione ridotta — solo fase
**SFT** — della ricetta _Fugu base_ del technical report di Sakana AI ("Sakana Fugu",
arXiv 2606.21228), pensata per essere integrata in un editor di codice AI.

Non si addestra un modello da zero: si parte da un LLM pre-addestrato **congelato**
e si allenano solo (a) una head di selezione e (b) poche scale di Singular-Value
Fine-tuning. Quindi è leggero da addestrare; il costo vero è generare le label
facendo girare i worker.

## Pool di worker (giugno 2026)

Tutti dietro un unico endpoint **OpenAI-compatibile via OpenRouter**.

| Modello        | Slug OpenRouter        | Forza                                                | Output $/1M |
| -------------- | ---------------------- | ---------------------------------------------------- | ----------- |
| GLM-5.2 (Z.ai) | `z-ai/glm-5.2`         | multimodale, coding/terminal/reasoning; token-hungry | ~4.40       |
| MiniMax M3     | `minimax/minimax-m3`   | multimodale, web/long-horizon, economico             | ~1.20       |
| Kimi K2.6      | `moonshotai/kimi-k2.6` | multimodale, coding/esecuzione, multi-agente         | ~4.00       |

⚠️ Gli slug di MiniMax e Kimi sono modelli nuovi: **verifica su
https://openrouter.ai/models** prima di assumere che siano corretti. Quello di GLM
è confermato. L'ordine in `config.worker_models` definisce l'indice di ogni worker
nei logit della head: **non riordinare** senza rigenerare le label.

## Come funziona (3 fasi)

1. **Dati** — task verificabili `q_i` con ground-truth `s_i` (`tasks.jsonl`).
2. **Label (costosa, cache-ata)** — per ogni task gira ogni worker `n` volte, valuta
   con un `Verifier`, media i reward `r̄_{i,j}`, poi softmax con temperatura → soft
   target `p_i` (distribuzione sui worker). Opzionale: penalità di costo (`cost_weight`).
3. **Training SFT** — un solo forward del backbone per ottenere l'hidden state della
   query → head → logit; loss `KL(p_i ‖ π_θ)`. Allena solo head + scale SVF.

Mappatura al paper: soft target = eq. (1), loss KL = eq. (2), SVF = Transformer².

## Mappa dei file

| File              | Responsabilità                                                               |
| ----------------- | ---------------------------------------------------------------------------- |
| `config.py`       | `RouterConfig`: backbone, pool, costi, iperparametri. Unico punto di config. |
| `schema.py`       | `Task`, `TaskScores` + IO JSONL. **Contratti dati**, vedi sotto.             |
| `workers.py`      | `OpenAICompatibleWorker` + `build_workers(cfg)`. Una `.run(prompt)->str`.    |
| `verifier.py`     | `Verifier` (protocol) + `CodingVerifier` (esegue test → reward 0..1).        |
| `rewards.py`      | `build_soft_targets(...)`: la fase 2, con reward cost-aware opzionale.       |
| `model.py`        | `SVFLinear`, `inject_svf`, `FuguRouter` (backbone congelato + head).         |
| `data.py`         | `RouterDataset` + `make_collate` (right-padding).                            |
| `train.py`        | loop SFT, loss KL, salva checkpoint (head + scale SVF).                      |
| `router_infer.py` | `RoutedClient`: instrada una query e dispaccia al worker.                    |
| `run_pipeline.py` | entrypoint: build label (cache) → training.                                  |
| `tasks.jsonl`     | esempi di task coding verificabili.                                          |

## Contratti dati (non rompere)

```python
Task(id: str, prompt: str, reference: Any, domain="coding", meta={})
# per il CodingVerifier: reference = {"tests": "<asserzioni python, una per riga>"}

TaskScores(task_id: str, mean_rewards: list[float], soft_target: list[float])
# len(mean_rewards) == len(soft_target) == len(config.worker_models), stesso ordine
```

## Setup & run

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                 # OPENROUTER_API_KEY — non committare .env
set -a && source .env && set +a
python run_pipeline.py tasks_smoke.jsonl   # smoke test (3 task)
python run_pipeline.py tasks.jsonl         # dataset completo (~101 task)
python router_infer.py                     # routing locale
python test_router.py "..."                # demo CLI
```

Le label sono cache-ate: alle run successive la fase costosa viene saltata. Per
rigenerarle, cancella `cache/soft_targets.jsonl`.

## Invarianti & gotcha (importanti per chi modifica)

- **Backbone congelato**: in `FuguRouter` solo i parametri che finiscono in `.z`
  (scale SVF) e la `head` sono allenabili. Non sbloccare il resto.
- **Right-padding**: l'hidden state di routing è preso all'ultimo token reale via
  `attention_mask.sum(1)-1`. Se cambi il padding, aggiorna quell'indice.
- **dtype**: backbone in bf16, head e SVF in float32 con cast nel forward. Mantieni i cast.
- **Ordine del pool** = ordine dei logit/label. Cambiarlo invalida i checkpoint.
- **Sandbox**: `CodingVerifier` esegue codice via `subprocess` SOLO per demo. In
  produzione va isolato (container effimero, no rete, no FS host).
- **SVD memoria**: applicare SVF solo a pochi layer (`q_proj`/`v_proj` ultimi 4).
  Su GPU piccola, `use_svf=False` (solo head) e si può cache-are l'hidden state.

## Stato attuale

✅ Pipeline SFT completa e coerente (label → training → inference)
✅ Pool a 3 modelli via OpenRouter, reward cost-aware opzionale (`cost_weight`, default 0)
🔲 Misura del costo _reale_ per task (vedi backlog)
🔲 Fase evolutiva (sep-CMA-ES) su task end-to-end
🔲 Harness di valutazione del router

## Backlog (dove puoi aiutare, in ordine di priorità)

1. **Costo reale per task**: leggere `usage` dalla risposta OpenRouter (token output)
   e usare `token × prezzo` invece del prezzo nominale in `worker_costs`. GLM-5.2 è
   token-hungry (~43k/task), quindi il costo nominale sottostima parecchio.
2. **Fast-path head-only**: quando `use_svf=False`, pre-calcolare e cache-are gli
   hidden state del backbone una volta sola, poi allenare solo la head in pochi minuti.
3. **Eval harness**: split train/val sui task, riportare accuracy di routing,
   "regret" vs oracolo (sceglie sempre il miglior worker), e costo medio.
4. **Verifier non-coding**: implementare `Verifier` per matematica (match risposta)
   e reasoning (judge model), per allargare il mix di domini.
5. **Sandbox del verifier**: sostituire il `subprocess` con esecuzione isolata.
6. **Fase 2 evolutiva**: sep-CMA-ES su task multi-turn end-to-end, inizializzando
   dai pesi SFT (come nel paper). Innesto naturale sopra `train.py`.

## Vincoli di stile

- Commenti e docstring in **italiano**; codice/identificatori in **inglese**.
- Niente dipendenze nuove senza motivo: lo stack è torch + transformers + openai + numpy.
- Mantieni `config.py` come unico punto di configurazione.
- Modifiche piccole e verificabili; se tocchi i contratti dati, aggiorna `schema.py`
  e questo file.
