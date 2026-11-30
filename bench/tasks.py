"""Zadania z LiveCodeBench: pobieranie, dekodowanie, wybór zadań do pilotażu i badania.

Dwa typy zadań:
  stdin       AtCoder (i Codeforces w starszych wydaniach): program czyta stdin i pisze na stdout.
  functional  LeetCode: klasa `Solution` z metodą `metadata.func_name`; wejście testu to argumenty
              w formacie JSON (po jednym w linii), wyjście to wartość zwracana w JSON.

Agenci dostają `AgentTask` (bez ukrytych testów). Pełny `Task` z testami prywatnymi widzi tylko ocena.

    uv run python -m bench.tasks download configs/pilot.yaml
    uv run python -m bench.tasks select configs/pilot.yaml --seed 2026 --out data/pilot_tasks.json
    uv run python -m bench.tasks show configs/pilot.yaml <question_id>
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import pickle
import random
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from bench.config import Config, load_config

TestType = Literal["stdin", "functional"]
DIFFICULTIES = ("easy", "medium", "hard")


class TestCase(BaseModel):
    model_config = ConfigDict(frozen=True)
    __test__ = False  # to nie jest klasa testowa pytesta

    input: str
    output: str


class AgentTask(BaseModel):
    """To, co widzą agenci: treść, kod startowy i przykłady z treści (testy publiczne)."""

    model_config = ConfigDict(frozen=True)

    question_id: str
    title: str
    platform: str
    difficulty: str
    statement: str
    starter_code: str
    test_type: TestType
    func_name: str | None
    public_tests: tuple[TestCase, ...]


class Task(AgentTask):
    contest_id: str
    contest_date: str
    private_tests: tuple[TestCase, ...]

    def for_agents(self) -> AgentTask:
        return AgentTask.model_validate(self.model_dump(include=set(AgentTask.model_fields)))

    @property
    def all_tests(self) -> tuple[TestCase, ...]:
        """Ocena końcowa, jak w LiveCodeBench: testy publiczne + prywatne."""
        return self.public_tests + self.private_tests


class _OnlyPlainData(pickle.Unpickler):
    """Testy prywatne są zapisane jako pickle (base64 + zlib). Pickle może wykonać dowolny kod,
    więc dopuszczamy tylko proste typy (w praktyce jest tam jeden napis z JSON-em)."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"Niedozwolony obiekt w danych: {module}.{name}")


def _decode_private(raw: str) -> list[dict]:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        data = _OnlyPlainData(io.BytesIO(zlib.decompress(base64.b64decode(raw.encode())))).load()
        return json.loads(data)


def _tests(items: list[dict], expected: TestType, qid: str) -> tuple[TestCase, ...]:
    for t in items:
        if t["testtype"] != expected:
            raise ValueError(f"{qid}: test typu {t['testtype']!r}, oczekiwano {expected!r}")
    return tuple(TestCase(input=t["input"], output=t["output"]) for t in items)


def parse_record(rec: dict) -> Task:
    qid = rec["question_id"]
    public = json.loads(rec["public_test_cases"])
    test_type: TestType = public[0]["testtype"]
    func_name = json.loads(rec["metadata"] or "{}").get("func_name")
    if (test_type == "functional") != (func_name is not None):
        raise ValueError(f"{qid}: typ testów {test_type!r}, a func_name={func_name!r}")
    return Task(
        question_id=qid,
        title=rec["question_title"],
        platform=rec["platform"],
        difficulty=rec["difficulty"],
        statement=rec["question_content"],
        starter_code=rec["starter_code"],
        test_type=test_type,
        func_name=func_name,
        public_tests=_tests(public, test_type, qid),
        private_tests=_tests(_decode_private(rec["private_test_cases"]), test_type, qid),
        contest_id=rec["contest_id"],
        contest_date=rec["contest_date"],
    )


def dataset_path(cfg: Config) -> Path:
    """Ścieżka do pliku zbioru; przy pierwszym użyciu pobiera go z Hugging Face (przypięta rewizja)."""
    t = cfg.tasks
    local = Path(t.cache_dir) / "livecodebench" / t.revision / t.data_file
    if not local.exists():
        from huggingface_hub import hf_hub_download

        hf_hub_download(t.dataset, t.data_file, repo_type="dataset", revision=t.revision, local_dir=local.parent)
    return local


def load_all(cfg: Config) -> list[Task]:
    with open(dataset_path(cfg), encoding="utf-8") as f:
        return [parse_record(json.loads(line)) for line in f if line.strip()]


def load_tasks(cfg: Config, ids: list[str] | None = None) -> list[Task]:
    """Zadania o podanych ID (domyślnie z pliku cfg.tasks.file), w kolejności z listy."""
    if ids is None:
        ids = [t["question_id"] for t in json.loads(Path(cfg.tasks.file).read_text())["tasks"]]
    by_id = {t.question_id: t for t in load_all(cfg)}
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise KeyError(f"Brak zadań w zbiorze: {missing}")
    return [by_id[i] for i in ids]


def select(tasks: list[Task], per_cell: int, seed: int, difficulties=DIFFICULTIES,
           exclude: set[str] = frozenset()) -> list[Task]:
    """Losowanie warstwowe: `per_cell` zadań na każdą parę (poziom, platforma), stały seed."""
    cells: dict[tuple[str, str], list[Task]] = defaultdict(list)
    for t in sorted(tasks, key=lambda t: t.question_id):
        if t.difficulty in difficulties and t.question_id not in exclude:
            cells[t.difficulty, t.platform].append(t)
    rng = random.Random(seed)
    out = []
    for d in difficulties:
        for key in sorted(k for k in cells if k[0] == d):
            pool = cells[key]
            if len(pool) < per_cell:
                raise ValueError(f"Za mało zadań w {key}: {len(pool)} < {per_cell}")
            out.extend(rng.sample(pool, per_cell))
    return out


def _summary(t: Task) -> dict:
    return {
        "question_id": t.question_id, "title": t.title, "platform": t.platform, "difficulty": t.difficulty,
        "test_type": t.test_type, "contest_date": t.contest_date,
        "n_public": len(t.public_tests), "n_private": len(t.private_tests),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download", help="pobierz plik zbioru (przypięta rewizja) do cfg.tasks.cache_dir").add_argument(
        "config")
    s = sub.add_parser("select", help="wylosuj zadania i zapisz listę ID")
    s.add_argument("config")
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--per-cell", type=int, default=1, help="zadań na parę (poziom, platforma)")
    s.add_argument("--difficulties", default=",".join(DIFFICULTIES))
    s.add_argument("--exclude", default="", help="plik z listą zadań do pominięcia (np. pilotaż)")
    s.add_argument("--out", required=True)
    sh = sub.add_parser("show", help="wypisz zadanie (treść i testy publiczne)")
    sh.add_argument("config")
    sh.add_argument("question_id")
    a = p.parse_args()
    cfg = load_config(a.config)

    if a.cmd == "download":
        tasks = load_all(cfg)
        print(f"{dataset_path(cfg)}: {len(tasks)} zadań")
    elif a.cmd == "select":
        exclude = set()
        if a.exclude:
            exclude = {t["question_id"] for t in json.loads(Path(a.exclude).read_text())["tasks"]}
        chosen = select(load_all(cfg), a.per_cell, a.seed, tuple(a.difficulties.split(",")), exclude)
        doc = {
            "dataset": cfg.tasks.dataset, "revision": cfg.tasks.revision, "data_file": cfg.tasks.data_file,
            "seed": a.seed, "per_cell": a.per_cell, "tasks": [_summary(t) for t in chosen],
        }
        Path(a.out).write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
        for t in chosen:
            print(json.dumps(_summary(t), ensure_ascii=False))
    else:
        (t,) = load_tasks(cfg, [a.question_id])
        print(json.dumps(_summary(t), indent=2, ensure_ascii=False))
        print("\n" + t.statement)
        if t.starter_code:
            print("\n--- starter code ---\n" + t.starter_code)
        for i, tc in enumerate(t.public_tests, 1):
            print(f"\n--- public test {i} ---\ninput:\n{tc.input}\noutput:\n{tc.output}")


if __name__ == "__main__":
    main()
