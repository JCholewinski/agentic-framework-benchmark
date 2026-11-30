"""Piaskownica: uruchamianie kodu agentów w osobnym procesie, z limitem czasu i zasobów.

Bez Dockera (instancja Vast.ai sama jest kontenerem). Każde uruchomienie:
  - osobny katalog tymczasowy jako katalog roboczy i HOME, usuwany po zakończeniu;
  - czyste środowisko (bez zmiennych z powłoki), PYTHONHASHSEED=0, wątki BLAS = 1;
  - limity: czas ściany (zabicie całej grupy procesów), CPU, pamięć (RLIMIT_AS), rozmiar plików;
  - wyjście do plików (nie do pamięci), więc nieskończone wypisywanie zatrzymuje RLIMIT_FSIZE.
To nie jest izolacja bezpieczeństwa (sieć i system plików są dostępne), tylko ochrona przed
przypadkowo złym kodem: pętlą, zużyciem pamięci, zalaniem dysku.

Używane przez narzędzia agentów (bench/tools.py) i ocenę końcową (bench/grader.py).
"""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from bench.config import SandboxCfg

HARNESS = Path(__file__).with_name("sandbox_harness.py")
EXIT_SETUP_ERROR = 70  # jak w sandbox_harness.py

Status = Literal["ok", "runtime_error", "timeout", "memory_limit", "output_limit", "setup_error"]


@dataclass
class ExecResult:
    status: Status
    exit_code: int | None
    stdout: str
    stderr: str
    duration_s: float
    call_result: dict | None = None  # tylko tryb "call": {"ok", "repr", "json"}

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def _env(workdir: str) -> dict[str, str]:
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": workdir,
        "TMPDIR": workdir,
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONHASHSEED": "0",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }


def _kill_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _classify(exit_code: int, timed_out: bool, stderr: str) -> Status:
    if timed_out or exit_code == -signal.SIGXCPU:
        return "timeout"
    if exit_code == -signal.SIGXFSZ:
        return "output_limit"
    if exit_code == EXIT_SETUP_ERROR:
        return "setup_error"
    if exit_code != 0:
        last = (stderr.strip().splitlines()[-1:] or [""])[0]
        if last.startswith("MemoryError"):
            return "memory_limit"
        # Python ignoruje SIGXFSZ, więc przekroczenie RLIMIT_FSIZE to OSError (errno 27, EFBIG).
        if "[Errno 27]" in last:
            return "output_limit"
        return "runtime_error"
    return "ok"


def execute(
    code: str,
    cfg: SandboxCfg,
    *,
    stdin: str = "",
    timeout_s: float | None = None,
    func_name: str | None = None,
    call_args: str | None = None,
    call_expected: str | None = None,
) -> ExecResult:
    """Uruchamia `code` jako program (domyślnie) albo, gdy podano `func_name`, wywołuje
    Solution().<func_name> z argumentami `call_args` (linie JSON) i porównuje z `call_expected`."""
    timeout_s = cfg.exec_timeout_s if timeout_s is None else timeout_s
    with tempfile.TemporaryDirectory(prefix="sbx_") as wd:
        w = Path(wd)
        (w / "solution.py").write_text(code, encoding="utf-8")
        (w / "stdin.txt").write_text(stdin, encoding="utf-8")
        limits = [str(cfg.memory_limit_mb), str(math.ceil(timeout_s) + 1), str(cfg.max_file_mb)]
        if func_name is None:
            argv = [sys.executable, "-B", "-s", "-P", str(HARNESS), "script", *limits]
        else:
            (w / "call_input.txt").write_text(call_args or "", encoding="utf-8")
            if call_expected is not None:
                (w / "call_expected.json").write_text(call_expected, encoding="utf-8")
            argv = [sys.executable, "-B", "-s", "-P", str(HARNESS), "call", *limits, func_name]

        timed_out = False
        with open(w / "stdin.txt", "rb") as fin, open(w / "_out", "wb") as fout, open(w / "_err", "wb") as ferr:
            start = time.monotonic()
            proc = subprocess.Popen(argv, cwd=wd, env=_env(wd), stdin=fin, stdout=fout, stderr=ferr,
                                    start_new_session=True)
            try:
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                _kill_group(proc.pid)
                proc.wait()
            duration = time.monotonic() - start
            _kill_group(proc.pid)  # procesy potomne, które program zostawił w tle

        stdout = (w / "_out").read_text(encoding="utf-8", errors="replace")
        stderr = (w / "_err").read_text(encoding="utf-8", errors="replace")
        status = _classify(proc.returncode, timed_out, stderr)
        call_result = None
        if func_name is not None and status == "ok":
            try:
                call_result = json.loads((w / "call_result.json").read_text(encoding="utf-8"))
            except (FileNotFoundError, json.JSONDecodeError):
                status = "runtime_error"
                stderr += "\n(no result returned)"
        return ExecResult(status, None if timed_out else proc.returncode, stdout, stderr, duration, call_result)


def truncate(text: str, limit: int) -> str:
    """Początek i koniec tekstu, gdy jest dłuższy niż `limit` znaków (dla agentów)."""
    if len(text) <= limit:
        return text
    head = limit * 2 // 3
    tail = limit - head
    return f"{text[:head]}\n... [{len(text) - limit} characters omitted] ...\n{text[-tail:]}"
