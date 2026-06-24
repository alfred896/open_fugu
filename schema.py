"""Schema dei dati: task verificabili (q_i, s_i) e label di routing (r̄, p_i)."""
from dataclasses import dataclass, field, asdict
from typing import Any
import json


@dataclass
class Task:
    id: str
    prompt: str                 # la query q_i da instradare
    reference: Any              # ground-truth s_i (per coding: {"tests": "..."} )
    domain: str = "coding"
    meta: dict = field(default_factory=dict)


@dataclass
class TaskScores:
    task_id: str
    mean_rewards: list          # r̄_{i,j}: reward medio di ogni worker (ordine = worker_models)
    soft_target: list           # p_i(j): distribuzione soft sui worker dopo softmax (eq. 1)


def read_tasks(path: str) -> list[Task]:
    with open(path) as f:
        return [Task(**json.loads(line)) for line in f if line.strip()]


def write_scores(path: str, scores: list[TaskScores]) -> None:
    with open(path, "w") as f:
        for s in scores:
            f.write(json.dumps(asdict(s)) + "\n")


def read_scores(path: str) -> list[TaskScores]:
    with open(path) as f:
        return [TaskScores(**json.loads(line)) for line in f if line.strip()]
