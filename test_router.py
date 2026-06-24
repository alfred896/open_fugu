#!/usr/bin/env python3
"""Demo CLI per testare il router addestrato.

Esempi:
    python test_router.py
    python test_router.py "Refactor this function to O(n)..."
    python test_router.py --complete "Scrivi two_sum in Python"
"""
import argparse
import sys

from config import RouterConfig
from router_infer import RoutedClient


def main():
    parser = argparse.ArgumentParser(description="Test routing Fugu (locale o con worker API)")
    parser.add_argument("query", nargs="?", help="Query da instradare")
    parser.add_argument(
        "--complete",
        action="store_true",
        help="Dopo il routing, chiama il worker scelto (costa API OpenRouter)",
    )
    args = parser.parse_args()

    query = args.query or (
        "Refactor this function to be O(n) and add type hints:\n"
        "def f(a):\n    ..."
    )

    print("[test_router] carico backbone + checkpoint...")
    client = RoutedClient(RouterConfig())

    if args.complete:
        print(f"[test_router] query: {query[:80]}{'...' if len(query) > 80 else ''}\n")
        out = client.complete(query)
        names = client.cfg.worker_models
        print("Worker scelto:", out["worker"])
        print("Probabilità:", dict(zip(names, [round(p, 3) for p in out["probs"]])))
        print("\n--- risposta ---\n")
        print(out["answer"])
        return

    j, name, probs = client.route(query)
    labels = client.cfg.worker_models
    print("Worker scelto:", name)
    print("Indice:", j)
    print("Probabilità:", dict(zip(labels, [round(p, 3) for p in probs])))


if __name__ == "__main__":
    try:
        main()
    except EnvironmentError as e:
        print(f"Errore: {e}", file=sys.stderr)
        sys.exit(1)
