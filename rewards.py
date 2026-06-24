"""Costruzione delle label di routing (fase 1, costosa).

Per ogni task q_i:
  1. fai girare OGNI worker M_j  n volte;
  2. valuta ogni output col Verifier -> reward;
  3. media i reward          -> r̄_{i,j}   (vettore s_i nel paper);
  4. softmax con temperatura -> p_i(j)     (eq. 1): distribuzione soft sui worker.

La distribuzione soft (non l'argmax) è il segnale di supervisione: dà un gradiente
più ricco e robusto quando più worker sono ugualmente capaci.

COSTO: questa fase è dominata dalle chiamate API ai worker frontier.
       totale chiamate ≈ |tasks| * |pool| * n_reps. Parallelizza per task/worker
       (ThreadPoolExecutor) e cache-a su disco: si fa UNA volta sola.
"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np

from schema import TaskScores, write_scores


def _softmax(x, tau):
    x = np.asarray(x, dtype=float) / tau
    x = x - x.max()
    e = np.exp(x)
    return (e / e.sum()).tolist()


def _mean_reward(worker, verifier, task, n_reps):
    rs = [verifier.score(worker.run(task.prompt), task.reference) for _ in range(n_reps)]
    return float(np.mean(rs))


def _norm_costs(costs):
    c = np.asarray(costs, dtype=float)
    span = c.max() - c.min()
    return (c - c.min()) / span if span > 0 else np.zeros_like(c)


def build_soft_targets(tasks, workers, verifier, n_reps, tau,
                       cache_path=None, max_workers=8,
                       costs=None, cost_weight=0.0):
    # penalita' di costo normalizzata in [0,1] sul pool (0 = piu' economico)
    cost_pen = _norm_costs(costs) * cost_weight if (costs and cost_weight > 0) else None
    scores = []
    for t in tasks:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            mean_rewards = list(ex.map(
                lambda w: _mean_reward(w, verifier, t, n_reps), workers))
        # reward effettivo = correttezza - peso * costo  (cost_weight=0 -> solo correttezza)
        eff = mean_rewards if cost_pen is None else (np.asarray(mean_rewards) - cost_pen).tolist()
        scores.append(TaskScores(
            task_id=t.id,
            mean_rewards=mean_rewards,   # salviamo SEMPRE la correttezza grezza, per ispezione
            soft_target=_softmax(eff, tau),
        ))
    if cache_path:
        write_scores(cache_path, scores)
    return scores
