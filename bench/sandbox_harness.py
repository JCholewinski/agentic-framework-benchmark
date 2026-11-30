"""Proces potomny piaskownicy (uruchamiany przez bench/sandbox.py, nie importować).

Tylko biblioteka standardowa. Ustawia limity zasobów na sobie (więc dotyczą też kodu agenta),
wykonuje prelude importów z ewaluacji LiveCodeBench, a potem kod z pliku `solution.py`:

    harness.py script <mem_mb> <cpu_s> <fsize_mb>
        kod jako program (__name__ == "__main__"), stdin/stdout jak u sędziego
    harness.py call <mem_mb> <cpu_s> <fsize_mb> <func_name>
        LeetCode: Solution().<func_name>(*args); argumenty z call_input.txt (JSON, po jednym w linii),
        oczekiwany wynik (opcjonalnie) z call_expected.json; wynik do call_result.json
"""

# exec i łapanie wszystkich wyjątków to tu cel: harness wykonuje kod agenta i raportuje każdą wywrotkę.
# ruff: noqa: S102, BLE001

import json
import resource
import sys
import traceback

# Prelude z lcb_runner/evaluation/testing_util.py (LiveCodeBench): rozwiązania mogą korzystać z tych nazw
# bez importu, tak samo jak w oficjalnej ewaluacji.
PRELUDE = (
    "from string import *\nfrom re import *\nfrom datetime import *\nfrom collections import *\n"
    "from heapq import *\nfrom bisect import *\nfrom copy import *\nfrom math import *\nfrom random import *\n"
    "from statistics import *\nfrom itertools import *\nfrom functools import *\nfrom operator import *\n"
    "from io import *\nfrom sys import *\nfrom json import *\nfrom builtins import *\nfrom typing import *\n"
    "import string\nimport re\nimport datetime\nimport collections\nimport heapq\nimport bisect\nimport copy\n"
    "import math\nimport random\nimport statistics\nimport itertools\nimport functools\nimport operator\n"
    "import io\nimport sys\nimport json\nsys.setrecursionlimit(50000)\n"
)
SOLUTION_FILE = "solution.py"
EXIT_SETUP_ERROR = 70  # błąd po stronie harnessu/zadania (np. brak metody), nie wywrotka programu


def set_limits(mem_mb: int, cpu_s: int, fsize_mb: int) -> None:
    limits = [
        (resource.RLIMIT_AS, mem_mb * 2**20),
        (resource.RLIMIT_CPU, cpu_s),
        (resource.RLIMIT_FSIZE, fsize_mb * 2**20),
        (resource.RLIMIT_CORE, 0),
    ]
    for res, value in limits:
        try:
            resource.setrlimit(res, (value, value))
        except (ValueError, OSError):
            pass  # np. macOS nie egzekwuje RLIMIT_AS; na instancji (Linux) działa


def print_user_traceback(exc: BaseException) -> None:
    """Traceback bez ramek harnessu (agent ma widzieć tylko swój kod)."""
    tb = exc.__traceback__
    while tb is not None and tb.tb_frame.f_code.co_filename != SOLUTION_FILE:
        tb = tb.tb_next
    traceback.print_exception(type(exc), exc, tb)


def load_namespace(name: str) -> dict:
    ns = {"__name__": name, "__builtins__": __builtins__}
    exec(compile(PRELUDE, "<prelude>", "exec"), ns)
    with open(SOLUTION_FILE, encoding="utf-8") as f:
        source = f.read()
    exec(compile(source, SOLUTION_FILE, "exec"), ns)
    return ns


def truncate(s: str, n: int = 1000) -> str:
    return s if len(s) <= n else s[: n // 2] + " ...(truncated)... " + s[-n // 2 :]


def run_script() -> int:
    try:
        load_namespace("__main__")
    except SystemExit as e:
        # Jak w LiveCodeBench: exit() w programie to zwykłe zakończenie.
        if e.code not in (None, 0) and not isinstance(e.code, int):
            print(e.code, file=sys.stderr)
    except BaseException as e:
        print_user_traceback(e)
        return 1
    return 0


def run_call(func_name: str) -> int:
    with open("call_input.txt", encoding="utf-8") as f:
        args = [json.loads(line) for line in f.read().split("\n")]
    expected = None
    try:
        with open("call_expected.json", encoding="utf-8") as f:
            expected = json.load(f)
        has_expected = True
    except FileNotFoundError:
        has_expected = False

    try:
        ns = load_namespace("solution")
        if "Solution" in ns:
            target = ns["Solution"]()
        else:  # LiveCodeBench dopuszcza też samą funkcję na poziomie modułu
            target = None
    except BaseException as e:
        print_user_traceback(e)
        return 1
    method = getattr(target, func_name, None) if target is not None else ns.get(func_name)
    if not callable(method):
        print(f"Program does not define Solution.{func_name}", file=sys.stderr)
        return EXIT_SETUP_ERROR
    try:
        result = method(*args)
    except BaseException as e:
        print_user_traceback(e)
        return 1
    sys.stdout.flush()
    if isinstance(result, tuple):  # jak w LiveCodeBench: krotka zamiast listy nie jest błędem
        result = list(result)
    out = {"repr": truncate(repr(result)), "ok": None}
    try:
        out["json"] = json.dumps(result)
    except (TypeError, ValueError):
        out["json"] = None
    if has_expected:
        try:
            out["ok"] = bool(result == expected)
        except Exception:
            out["ok"] = False
    with open("call_result.json", "w", encoding="utf-8") as f:
        json.dump(out, f)
    return 0


def main() -> int:
    mode = sys.argv[1]
    set_limits(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
    if mode == "script":
        return run_script()
    if mode == "call":
        return run_call(sys.argv[5])
    print(f"unknown mode {mode}", file=sys.stderr)
    return EXIT_SETUP_ERROR


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    sys.exit(code)
