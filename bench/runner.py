"""Runner: przebiegi (konfiguracja × zadanie × powtórzenie), limity, statusy, ocena i zapis wyników.

    uv run python -m bench.runner configs/pilot.yaml --frameworks langgraph_explicit
    uv run python -m bench.runner configs/pilot.yaml --frameworks langgraph_explicit,maf_workflow --reps 3
    uv run python -m bench.runner configs/pilot.yaml --frameworks crewai_hierarchical --task-ids abc388_b
    uv run python -m bench.runner configs/pilot.yaml --frameworks ... --resume results/runs/<partia>

Kolejność: dla każdego powtórzenia, dla każdego zadania, po kolei wszystkie konfiguracje (przeplatanie, żeby
różnice w czasie między instancjami / porami nie trafiały w jedną konfigurację). Powtórzenie r ma seed
generation.seed + r - 1, ten sam dla wszystkich konfiguracji i zadań; proxy wstawia go do każdego zapytania.

Każdy przebieg działa w osobnym procesie (`python -m bench.runner child <spec.json>`): po przekroczeniu
limits.run_timeout_s runner zabija go razem z procesami potomnymi, a proxy przerywa jego zapytania do vLLM.
Czas liczymy od chwili, gdy proces potomny zaimportował framework (import nie wlicza się do czasu przebiegu).
Proces potomny dostaje zadanie bez ukrytych testów; ocenę robi runner po zakończeniu przebiegu.

Statusy przebiegu:
  completed         framework zakończył pracę (poprawność programu to osobne pole `correct`)
  timeout           przekroczony limits.run_timeout_s
  context_overflow  przebieg przerwany przez przekroczenie kontekstu modelu (400 z vLLM)
  llm_call_limit    przebieg przerwany przez limit zapytań do modelu (limits.max_llm_calls)
  framework_error   inny wyjątek albo awaria procesu frameworka (wynik konfiguracji)
  infra_error       niedostępny vLLM / proxy (nie wynik konfiguracji; --resume powtarza takie przebiegi)
Wyniki <output.results_dir>/runs/<partia>/:
  meta.json               config, commit, wersje pakietów, model z vLLM, GPU
  runs.jsonl              jeden wiersz na przebieg (RunResult)
  events/<run_id>.jsonl   zdarzenia przebiegu: wywołania narzędzi, programy Wykonawcy, werdykty
  logs/<run_id>.log       wyjście procesu frameworka
Log zapytań do modelu: <proxy.log_dir>/<run_id>.jsonl
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import secrets
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import httpx

from bench.config import Config, load_config
from bench.context import EventLog, RunContext
from bench.grader import grade
from bench.proxy import ProxyClient
from bench.tasks import AgentTask, Task, load_tasks

ROOT = Path(__file__).resolve().parents[1]

FRAMEWORKS = {
    "langgraph_explicit": "frameworks.langgraph_explicit",
    "maf_workflow": "frameworks.maf_workflow",
    "crewai_hierarchical": "frameworks.crewai_hierarchical",
    "maf_magentic": "frameworks.maf_magentic",
    "adk_delegated": "frameworks.adk_delegated",
}
PACKAGES = ("langgraph", "langchain-openai", "crewai", "agent-framework-core", "agent-framework-openai",
            "agent-framework-orchestrations", "google-adk", "litellm", "openai", "httpx", "pydantic")
START_TIMEOUT_S = 180  # start procesu potomnego i import frameworka
STATUSES = ("completed", "timeout", "context_overflow", "llm_call_limit", "framework_error", "infra_error")


def framework_module(name: str) -> str:
    """Nazwa konfiguracji z FRAMEWORKS albo pełna ścieżka modułu (np. w testach)."""
    return FRAMEWORKS.get(name, name)


# --- proces potomny -----------------------------------------------------------------------------------


def _exception_text(e: BaseException) -> str:
    parts, seen = [], set()
    while e is not None and id(e) not in seen and len(parts) < 6:
        seen.add(id(e))
        parts.append(f"{type(e).__module__}.{type(e).__qualname__}: {e}")
        e = e.__cause__ or e.__context__
    return "\n<- ".join(parts)[:6000]


def child_main(spec_path: str) -> None:
    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    events = EventLog(spec["events"])
    try:
        cfg = load_config(spec["config"])
        task = AgentTask.model_validate(spec["task"])
        module = importlib.import_module(framework_module(spec["framework"]))
        ctx = RunContext(task, cfg, spec["run_id"], spec["seed"], events)
        events.write("start", framework=spec["framework"], pid=os.getpid())
        module.run(ctx)
        out = {"outcome": "ok"}
    except BaseException as e:  # noqa: BLE001 (każdy wyjątek frameworka to wynik przebiegu)
        out = {"outcome": "exception", "error": _exception_text(e), "traceback": traceback.format_exc()[-8000:]}
    events.write("end", outcome=out["outcome"])
    Path(spec["result"]).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)  # bez czekania na wątki frameworków (np. telemetria)


# --- infrastruktura -----------------------------------------------------------------------------------


def _vllm_url(cfg: Config) -> str:
    return f"http://{cfg.endpoints.host}:{cfg.vllm.port}"


def check_infra(cfg: Config, attempts: int = 3) -> str | None:
    """None, gdy proxy i vLLM odpowiadają; inaczej opis problemu."""
    problem = None
    for i in range(attempts):
        try:
            httpx.get(f"http://{cfg.endpoints.host}:{cfg.endpoints.proxy_port}/health", timeout=5).raise_for_status()
            httpx.get(f"{_vllm_url(cfg)}/v1/models", timeout=5).raise_for_status()
            return None
        except httpx.HTTPError as e:
            problem = repr(e)
            if i + 1 < attempts:
                time.sleep(10)
    return problem


def wait_vllm_idle(cfg: Config, timeout_s: float = 120) -> float:
    """Czeka, aż vLLM nie przetwarza żadnego zapytania (np. resztek przerwanego przebiegu); zwraca czas czekania."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            text = httpx.get(f"{_vllm_url(cfg)}/metrics", timeout=5).text
        except httpx.HTTPError:
            return 0.0
        running = [float(line.rsplit(" ", 1)[1]) for line in text.splitlines()
                   if line.startswith("vllm:num_requests_running")]
        if not running or sum(running) == 0:
            break
        time.sleep(1)
    return time.monotonic() - t0


def _git() -> dict:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def _versions() -> dict:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out


def _gpu() -> str | None:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                              check=False, capture_output=True, text=True, timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def make_meta(cfg: Config, config_path: str, batch: str) -> dict:
    try:
        models = httpx.get(f"{_vllm_url(cfg)}/v1/models", timeout=5).json()
    except (httpx.HTTPError, ValueError):
        models = None
    return {
        "batch": batch, "created_at": datetime.now().isoformat(timespec="seconds"), "argv": sys.argv,
        "config_path": config_path, "config": cfg.model_dump(), "git": _git(), "packages": _versions(),
        "vllm_models": models, "gpu": _gpu(), "host": platform.node(), "python": platform.python_version(),
    }


# --- jeden przebieg -----------------------------------------------------------------------------------


def _kill(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _wait_start(events_path: Path, proc: subprocess.Popen, timeout_s: float) -> float | None:
    """Czas zdarzenia `start` z procesu potomnego (None, gdy proces skończył się albo nie wystartował na czas)."""
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        for ev in EventLog.read(events_path)[:3]:
            if ev.get("kind") == "start":
                return ev["t"]
        if proc.poll() is not None:
            return None
        time.sleep(0.2)
    return None


def classify(timed_out: bool, started: bool, child: dict | None, proxy: dict, returncode: int | None
             ) -> tuple[str, str | None]:
    if timed_out:
        return "timeout", None
    if child is None:
        return "framework_error", f"framework process ended without a result (exit code {returncode})"
    if child["outcome"] == "ok":
        return "completed", None
    err = child.get("error") or ""
    if not started:
        return "framework_error", err
    low = err.lower()
    if proxy.get("call_limit_hit") or "llm_call_limit" in low:
        return "llm_call_limit", err
    if proxy.get("context_overflow") or "maximum context length" in low:
        return "context_overflow", err
    if any(m in low for m in ("apiconnectionerror", "connecterror", "connection refused", "upstream_error")):
        return "infra_error", err
    return "framework_error", err


def _grade_summary(g) -> dict:
    ff = g.first_failure
    return {"passed": g.passed, "n_passed": g.n_passed, "n_tests": g.n_tests,
            "first_failure": ff.verdict if ff else None}


def summarize(events: list[dict], task: Task, cfg: Config) -> dict:
    """Metryki przebiegu ze zdarzeń + ocena programów na ukrytych testach (każdy różny program raz)."""
    subs = [e for e in events if e["kind"] == "submission"]
    verdicts = [e for e in events if e["kind"] == "verdict"]
    finals = [e for e in events if e["kind"] == "final"]
    tools = [e for e in events if e["kind"] == "tool"]

    if finals:
        final_code, final_source = finals[-1].get("code"), "final"
    elif subs:
        final_code, final_source = subs[-1].get("code"), "last_submission"
    else:
        final_code, final_source = None, None

    grades: dict[str, dict] = {}

    def graded(code: str | None) -> dict:
        key = code or ""
        if key not in grades:
            grades[key] = _grade_summary(grade(code, task, cfg.sandbox))
        return grades[key]

    final_grade = graded(final_code)
    sub_rows = [{"index": s["index"], "agent": s.get("agent"), "has_code": s["has_code"],
                 "correct": graded(s.get("code"))["passed"]} for s in subs]
    code_by_sub = {s["index"]: s.get("code") for s in subs}
    verdict_rows = []
    for v in verdicts:
        sub = v.get("submission")
        verdict_rows.append({
            "iteration": v["iteration"], "submission": sub, "verdict": v["verdict"], "format": v["format"],
            "has_code": v["has_code"], "feedback": v["feedback"],
            "program_correct": graded(code_by_sub.get(sub))["passed"] if sub else None,
        })

    by_agent_tool: dict[str, int] = {}
    results: dict[str, int] = {}
    for t in tools:
        key = f"{t['agent']}.{t['tool']}"
        by_agent_tool[key] = by_agent_tool.get(key, 0) + 1
        r = (t.get("detail") or {}).get("result")
        if r:
            results[r] = results.get(r, 0) + 1

    return {
        "correct": final_grade["passed"],
        "final": {"source": final_source, "code": final_code, "grade": final_grade},
        "iterations": len(verdicts),
        "final_verdict": verdicts[-1]["verdict"] if verdicts else None,
        "submissions": sub_rows,
        "verdicts": verdict_rows,
        "counts": {
            "submissions_without_code": sum(not s["has_code"] for s in subs),
            "json_format_errors": sum(v["format"] != "ok" for v in verdicts),
            "invalid_verdicts": sum(v["format"] == "invalid" for v in verdicts),
            "role_violations": sum(bool(v["has_code"]) for v in verdicts),
        },
        "tools": {
            "calls": len(tools), "by_agent_tool": by_agent_tool, "results": results,
            "bad_arguments": sum(t["status"] == "bad_arguments" for t in tools),
            "tool_exceptions": sum(t["status"] == "tool_exception" for t in tools),
            "tool_call_limit": sum(t["status"] == "call_limit" for t in tools),
        },
    }


def run_one(cfg: Config, config_path: str, task: Task, framework: str, rep: int, seed: int, batch_dir: Path,
            proxy: ProxyClient) -> dict:
    run_id = f"{framework.rsplit('.', 1)[-1]}-{task.question_id}-r{rep}-{secrets.token_hex(3)}"
    events_path = batch_dir / "events" / f"{run_id}.jsonl"
    spec_path = batch_dir / "specs" / f"{run_id}.json"
    result_path = batch_dir / "specs" / f"{run_id}.result.json"
    log_path = batch_dir / "logs" / f"{run_id}.log"
    for p in (events_path, spec_path, log_path):
        p.parent.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(json.dumps({
        "config": config_path, "framework": framework, "run_id": run_id, "seed": seed,
        "task": task.for_agents().model_dump(), "events": str(events_path), "result": str(result_path),
    }, ensure_ascii=False), encoding="utf-8")

    waited = wait_vllm_idle(cfg)
    proxy.register(run_id, seed, cfg.limits.max_llm_calls)
    started_at = datetime.now().isoformat(timespec="seconds")
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    env.pop("VIRTUAL_ENV", None)
    with open(log_path, "w", encoding="utf-8") as log:
        proc = subprocess.Popen([sys.executable, "-m", "bench.runner", "child", str(spec_path)], cwd=ROOT,
                                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True, env=env)
        t_start = _wait_start(events_path, proc, START_TIMEOUT_S)
        timed_out = False
        if t_start is None:
            if proc.poll() is None:
                _kill(proc)
        else:
            try:
                proc.wait(timeout=max(0.0, t_start + cfg.limits.run_timeout_s - time.time()))
            except subprocess.TimeoutExpired:
                timed_out = True
                _kill(proc)
        proc.wait()
    t_end = time.time()
    _kill(proc)  # resztki procesów z tej samej grupy (np. wątki/pod-procesy frameworka)

    proxy_summary = proxy.close(run_id)
    events = EventLog.read(events_path)
    child = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else None
    status, error = classify(timed_out, t_start is not None, child, proxy_summary, proc.returncode)
    end = next((e["t"] for e in reversed(events) if e["kind"] == "end"), t_end)
    metrics = summarize(events, task, cfg)
    return {
        "run_id": run_id, "batch": batch_dir.name, "framework": framework, "task_id": task.question_id,
        "difficulty": task.difficulty, "platform": task.platform, "test_type": task.test_type,
        "rep": rep, "seed": seed, "status": status, "error": error, "started_at": started_at,
        "wall_time_s": round(end - t_start, 2) if t_start else None, "waited_for_vllm_s": round(waited, 1),
        **metrics,
        "proxy": proxy_summary,
        "events_path": str(events_path.relative_to(ROOT)) if events_path.is_relative_to(ROOT) else str(events_path),
    }


# --- partia przebiegów ----------------------------------------------------------------------------------


def _line(i: int, n: int, r: dict) -> str:
    p = r["proxy"]
    tok = (p.get("prompt_tokens") or 0) + (p.get("completion_tokens") or 0)
    wall = f"{r['wall_time_s']:.0f} s" if r["wall_time_s"] is not None else "-"
    return (f"[{i}/{n}] {r['framework']} {r['task_id']} r{r['rep']}: {r['status']}, "
            f"{'POPRAWNY' if r['correct'] else 'niepoprawny'}, iteracje {r['iterations']}, {wall}, "
            f"{p.get('calls', 0)} zapytań, {tok / 1000:.1f}k tokenów")


def main() -> None:
    if len(sys.argv) >= 3 and sys.argv[1] == "child":
        child_main(sys.argv[2])
        return
    p = argparse.ArgumentParser(description="Przebiegi konfiguracji na zadaniach (patrz docstring modułu)")
    p.add_argument("config")
    p.add_argument("--frameworks", required=True, help="nazwy z FRAMEWORKS, po przecinku")
    p.add_argument("--tasks", help="plik z listą zadań (domyślnie tasks.file z configu)")
    p.add_argument("--task-ids", help="ID zadań po przecinku (zamiast pliku)")
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--label", default="", help="dopisek do nazwy partii")
    p.add_argument("--resume", help="katalog partii do dokończenia")
    a = p.parse_args()

    cfg = load_config(a.config)
    frameworks = [f.strip() for f in a.frameworks.split(",") if f.strip()]
    if a.task_ids:
        ids = [t.strip() for t in a.task_ids.split(",") if t.strip()]
    else:
        ids = [t["question_id"] for t in json.loads(Path(a.tasks or cfg.tasks.file).read_text())["tasks"]]
    tasks = load_tasks(cfg, ids)

    if a.resume:
        batch_dir = Path(a.resume)
        meta = json.loads((batch_dir / "meta.json").read_text())
        if meta["config"] != cfg.model_dump():
            sys.exit("!! Config różni się od tego, z którym zaczęto partię (meta.json); nie dokańczam.")
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        label = a.label or "-".join(f.rsplit(".", 1)[-1] for f in frameworks)
        batch_dir = Path(cfg.output.results_dir) / "runs" / f"{stamp}_{label}"
        batch_dir.mkdir(parents=True, exist_ok=False)

    problem = check_infra(cfg)
    if problem:
        sys.exit(f"!! proxy albo vLLM nie odpowiada: {problem}")
    if not a.resume:
        (batch_dir / "meta.json").write_text(json.dumps(make_meta(cfg, a.config, batch_dir.name), indent=2,
                                                        ensure_ascii=False, default=str))

    runs_path = batch_dir / "runs.jsonl"
    done = set()
    if runs_path.exists():
        for line in runs_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r["status"] != "infra_error":
                done.add((r["framework"], r["task_id"], r["rep"]))

    plan = [(rep, t, fw) for rep in range(1, a.reps + 1) for t in tasks for fw in frameworks
            if (fw, t.question_id, rep) not in done]
    print(f">> partia {batch_dir} | {len(plan)} przebiegów do wykonania ({len(done)} już zrobionych)")
    proxy = ProxyClient(cfg)
    for i, (rep, task, fw) in enumerate(plan, 1):
        result = run_one(cfg, a.config, task, fw, rep, cfg.generation.seed + rep - 1, batch_dir, proxy)
        with open(runs_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(_line(i, len(plan), result), flush=True)
        if result["status"] == "infra_error" and (problem := check_infra(cfg)):
            sys.exit(f"!! infrastruktura niedostępna ({problem}); dokończ później z --resume {batch_dir}")
    print(f">> gotowe: {runs_path}")


if __name__ == "__main__":
    main()
