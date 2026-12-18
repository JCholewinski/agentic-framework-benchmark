# agent-bench

Porównanie frameworków agentowych (LangGraph, Microsoft Agent Framework, CrewAI, Google ADK)
z mniejszym modelem językowym uruchamianym lokalnie (Qwen3.8-27B, 4-bit, vLLM) na zadaniach z LiveCodeBench.

Pełny opis projektu, decyzje i obecny etap: [CLAUDE.md](CLAUDE.md).

## Gdzie co działa

- **Lokalnie** tylko piszemy kod.
- **Na instancji Vast.ai** (RTX 3090) uruchamiamy wszystko: vLLM, proxy, runner, piaskownicę i ocenę.

## Środowisko

Zależności są przypięte w `pyproject.toml` i `uv.lock` ([uv](https://docs.astral.sh/uv/)). Python 3.12.

Na instancji Vast.ai:

```bash
git clone <adres repo> agent-bench && cd agent-bench
bash scripts/setup_vastai.sh
```

## Instancja Vast.ai

- GPU: 1× RTX 3090 (24 GB).
- Obraz: `vllm/vllm-openai:v0.34.0`, tryb uruchomienia SSH (obraz domyślnie sam startuje serwer, a my startujemy go skryptem).
- Filtr „Max CUDA” ≥ 13.0: obraz vLLM 0.34.0 jest zbudowany na CUDA 13.0, co wymaga sterownika NVIDIA ≥ 580.
- Dysk ≥ 80 GB (wagi ~20 GB, obraz, środowiska, dane), RAM ≥ 32 GB, CPU ≥ 8 rdzeni (piaskownica), szybkie łącze (pobieranie wag).
- Model `RedHatAI/Qwen3.8-27B-INT4` jest publiczny, więc token Hugging Face nie jest potrzebny.
- Uwaga na **szablon vLLM od Vast.ai**: przy starcie sam uruchamia vLLM z innym modelem (np. `Qwen/Qwen3.5-9B`),
  który zajmuje ~21 GB VRAM, a jego proxy (`caddy`) trzyma port 8000. Dlatego nasz vLLM działa na porcie 8100.
  Serwer z szablonu trzeba zatrzymać po każdym starcie instancji. Robi to automatycznie `scripts/onstart_vastai.sh`
  (niżej); ręcznie (`start_vllm.sh` wykrywa zajęty GPU):

  ```bash
  supervisorctl stop vllm
  ps -eo pid,ppid,cmd | grep -i vllm | grep -v grep    # zostają: `vllm serve ...` i VLLM::EngineCore
  kill <PID vllm serve> <PID EngineCore>               # numery z poprzedniej komendy
  ```

### Własny szablon: automatyczny start

W panelu Vast.ai: kopia używanego szablonu vLLM (Templates → edycja → zapis jako własny), a w polu
**On-start script** na końcu (istniejącej zawartości nie usuwać) jedna linia:

```bash
cd /workspace && (git -C agent-bench pull --ff-only || git clone https://github.com/JCholewinski/agentic-framework-benchmark.git agent-bench); nohup bash agent-bench/scripts/onstart_vastai.sh >/dev/null 2>&1 &
```

Przy każdym starcie instancji skrypt zatrzymuje vLLM z szablonu, uruchamia `setup_vastai.sh`, startuje nasz vLLM
w sesji tmux `vllm` i proxy w sesji `proxy`, a na końcu czeka, aż oba odpowiadają. Po zalogowaniu:

```bash
tail -f /workspace/agent-bench/logs/onstart_*.log    # postęp; na końcu „GOTOWE”
tmux attach -t vllm                                   # podgląd serwera; wyjście bez zatrzymania: Ctrl+b, potem d
```

Wagi modelu leżą w `/workspace/hf`, więc zatrzymana (Stop, nie Destroy) instancja po ponownym starcie ich nie pobiera.
Restart serwerów po zmianie configu: `tmux kill-session -t vllm; tmux kill-session -t proxy; bash scripts/onstart_vastai.sh`.

## Serwer vLLM i test modelu (krok 2)

Najprościej użyć instancji z obrazu Dockera `vllm/vllm-openai:v0.34.0`; bez niego skrypt sam zainstaluje
vLLM w osobnym środowisku (`/workspace/vllm-env`). Wagi modelu (~20 GB) trafiają do `/workspace/hf`.

```bash
tmux new -s vllm
bash scripts/start_vllm.sh configs/pilot.yaml            # opcjonalnie: --set max_model_len=49152
```

W drugim oknie, gdy serwer zgłosi gotowość:

```bash
uv run python scripts/check_vllm.py configs/pilot.yaml --vllm-log logs/vllm_<data>.log
```

Raport trafia do `results/checks/`.

## Zadania, ocena, proxy (kroki 3–4)

`setup_vastai.sh` pobiera zbiór LiveCodeBench (~134 MB, przypięta rewizja) do `data/cache/`.

```bash
uv run pytest                                              # testy bez GPU
uv run python scripts/check_grader.py configs/pilot.yaml   # ocena na ukrytych testach zadań pilotażowych
uv run python -m bench.tasks show configs/pilot.yaml abc388_b
```

Proxy działa obok vLLM (np. w drugim oknie tmux). Frameworki łączą się tylko przez nie:

```bash
uv run python -m bench.proxy configs/pilot.yaml
uv run python scripts/check_proxy.py configs/pilot.yaml    # test proxy i narzędzi z prawdziwym modelem
```

## Przebiegi (runner)

Wymaga działających vLLM i proxy. Każdy przebieg w osobnym procesie, z limitami z configu (`limits`):

```bash
uv run python -m bench.runner configs/pilot.yaml --frameworks langgraph_explicit
uv run python -m bench.runner configs/pilot.yaml --frameworks maf_workflow
uv run python -m bench.runner configs/pilot.yaml --frameworks langgraph_explicit,maf_workflow --reps 3
uv run python -m bench.runner configs/pilot.yaml --frameworks crewai_hierarchical,maf_magentic
uv run python -m bench.runner configs/pilot.yaml --frameworks langgraph_explicit --resume results/runs/<partia>
```

Wariant z mniejszym modelem (Qwen3.5-9B, `configs/pilot_9b.yaml`): vLLM i proxy muszą być uruchomione z tym samym configiem co runner:

```bash
bash scripts/onstart_vastai.sh configs/pilot_9b.yaml
uv run python -m bench.runner configs/pilot_9b.yaml --frameworks langgraph_explicit,maf_workflow --label 9b
```

Wyniki w `results/runs/<partia>/`: `runs.jsonl` (wiersz na przebieg), `meta.json`, `events/`, `logs/`.

## Zależności

Zmiana lub dodanie zależności (lokalnie), potem commit `pyproject.toml` i `uv.lock`:

```bash
uv add --no-sync --bounds exact <pakiet>
```

## Struktura

```
configs/      konfiguracje eksperymentu (model, adresy, limity)
data/         ID zadań pilotażowych i próby głównej
bench/        wspólne elementy: zadania, piaskownica, ocena, narzędzia, prompty, proxy, runner
tests/        testy jednostkowe (pytest, bez GPU)
frameworks/   implementacje konfiguracji (po jednej na framework i tryb)
scripts/      skrypty uruchomieniowe (setup instancji, start vLLM)
results/      wyniki przebiegów (JSONL)
analysis/     analiza wyników
```
