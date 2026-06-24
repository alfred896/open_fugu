"""Verifier: assegna un reward in [0,1] all'output di un worker rispetto alla ground-truth.

Per il coding eseguiamo la soluzione contro una test-suite.
ATTENZIONE: in produzione esegui SEMPRE in sandbox isolata (container effimero,
seccomp/nsjail, niente rete, niente FS host). Lo subprocess qui sotto è solo per demo.
"""
import os
import re
import subprocess
import tempfile
from typing import Any, Protocol


class Verifier(Protocol):
    def score(self, output: str, reference: Any) -> float: ...


def extract_code(text: str) -> str:
    """Estrae l'ultimo blocco di codice ```...```; se assente, usa tutto il testo."""
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", text, re.DOTALL)
    return blocks[-1].strip() if blocks else text.strip()


class CodingVerifier:
    """reward = frazione di test superati (0..1).

    reference = {"tests": "<codice python con asserzioni / pytest-style>",
                 "entrypoint": "nome_funzione"}  (entrypoint opzionale)
    """
    def __init__(self, timeout: int = 10):
        self.timeout = timeout

    def score(self, output: str, reference: dict) -> float:
        code = extract_code(output)
        tests = reference["tests"]
        # ogni asserzione su una riga -> conteggio granulare dei test superati
        harness = (
            code
            + "\n\n__passed = 0\n__total = 0\n"
            + "for __t in __TESTS__:\n"
            + "    __total += 1\n"
            + "    try:\n        exec(__t); __passed += 1\n"
            + "    except Exception:\n        pass\n"
            + "print(f'SCORE {__passed}/{__total}')\n"
        )
        test_list = [t for t in tests.splitlines() if t.strip()]
        harness = harness.replace("__TESTS__", repr(test_list))
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
            f.write(harness)
            path = f.name
        try:
            p = subprocess.run(["python", path], capture_output=True,
                               text=True, timeout=self.timeout)
            m = re.search(r"SCORE (\d+)/(\d+)", p.stdout)
            if not m:
                return 0.0
            passed, total = int(m.group(1)), int(m.group(2))
            return passed / total if total else 0.0
        except subprocess.TimeoutExpired:
            return 0.0
        finally:
            os.unlink(path)
