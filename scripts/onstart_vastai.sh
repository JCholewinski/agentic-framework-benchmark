#!/usr/bin/env bash
# Przygotowanie instancji Vast.ai przy każdym jej starcie (pole „On-start script” własnego szablonu).
#
# W szablonie dopisać NA KOŃCU pola On-start (istniejącej zawartości nie usuwać), jedna linia:
#
#   cd /workspace && (git -C agent-bench pull --ff-only || git clone https://github.com/JCholewinski/agentic-framework-benchmark.git agent-bench); nohup bash agent-bench/scripts/onstart_vastai.sh >/dev/null 2>&1 &
#
# Skrypt działa w tle (nohup), więc nie blokuje startu instancji. Kolejno:
#   1. zatrzymuje vLLM uruchamiany przez szablon Vast.ai (supervisorctl stop vllm, potem jego procesy)
#      i czeka, aż GPU będzie wolny; innych usług Vast (caddy, jupyter, portal...) nie rusza;
#   2. przygotowuje środowisko: scripts/setup_vastai.sh (uv, zależności z uv.lock, zbiór LiveCodeBench);
#   3. startuje nasz vLLM w sesji tmux `vllm` (scripts/start_vllm.sh) i proxy w sesji `proxy`;
#   4. czeka, aż oba odpowiadają, i wypisuje „GOTOWE”.
#
# Postęp:   tail -f /workspace/agent-bench/logs/onstart_*.log
# Serwery:  tmux attach -t vllm   /   tmux attach -t proxy   (wyjście bez zatrzymywania: Ctrl+b, potem d)
#
# Ręcznie: bash scripts/onstart_vastai.sh [config]   (domyślnie configs/pilot.yaml)
# Działającej sesji `vllm` / `proxy` skrypt nie rusza. Restart po zmianie configu:
#   tmux kill-session -t vllm; tmux kill-session -t proxy; bash scripts/onstart_vastai.sh
set -uo pipefail

export PATH="$HOME/.local/bin:$PATH"
export HF_HOME="${HF_HOME:-/workspace/hf}"
export TERM="${TERM:-xterm-256color}"
unset VIRTUAL_ENV   # szablony Vast.ai aktywują /venv/main; uv i tak używa .venv projektu

VLLM_READY_TIMEOUT_S="${VLLM_READY_TIMEOUT_S:-3600}"   # pierwsze pobranie wag (~20 GB) bywa długie
STAMP="$(date +%Y%m%d_%H%M%S)"

log() { echo "[$(date +%H:%M:%S)] $*"; }
fail() { log "!! $*"; exit 1; }

gpu_pids() { nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ' | grep -v '^$'; }
vllm_pids() { pgrep -f "vllm serve" ; pgrep -f "VLLM::EngineCore" ; }

wait_gpu_free() {  # $1 = ile sekund czekać
    local i
    for ((i = 0; i < $1; i += 2)); do
        [[ -z "$(gpu_pids)" ]] && return 0
        sleep 2
    done
    [[ -z "$(gpu_pids)" ]]
}

stop_template_vllm() {
    # Szablon vLLM od Vast.ai uruchamia przez supervisora własny serwer (inny model), który zajmuje GPU.
    # Zatrzymujemy go przez supervisora (inaczej zrestartowałby go po zabiciu procesu).
    if command -v supervisorctl >/dev/null 2>&1; then
        local out i
        for ((i = 0; i < 120; i += 2)); do   # supervisor może jeszcze startować
            out="$(supervisorctl status vllm 2>&1)"
            if ! grep -qiE "refused|no such file|connection|unix://" <<<"$out"; then break; fi
            sleep 2
        done
        if grep -qi "no such process" <<<"$out"; then
            log "supervisor: brak programu vllm w szablonie"
        elif grep -qiE "refused|no such file|connection|unix://" <<<"$out"; then
            log "supervisor nie odpowiada ($out); pomijam"
        else
            log "supervisor: $out"
            supervisorctl stop vllm || true
        fi
    fi

    local pids
    pids="$(vllm_pids | sort -u | tr '\n' ' ')"
    if [[ -n "${pids// /}" ]]; then
        log "Kończę procesy vLLM z szablonu: $pids"
        # shellcheck disable=SC2086
        kill $pids 2>/dev/null || true
    fi
    if ! wait_gpu_free 60; then
        pids="$( (vllm_pids; gpu_pids) | sort -u | tr '\n' ' ')"
        log "GPU nadal zajęty, kill -9: $pids"
        # shellcheck disable=SC2086
        kill -9 $pids 2>/dev/null || true
        wait_gpu_free 30 || fail "GPU nadal zajęty: $(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader)"
    fi
    log "GPU wolny"
}

wait_url() {  # $1 = adres, $2 = limit w sekundach, $3 = proces, który musi żyć (wzorzec pgrep -f)
    local i
    for ((i = 0; i < $2; i += 5)); do
        curl -sf -o /dev/null "$1" && return 0
        if [[ -n "${3:-}" ]] && ! pgrep -f "$3" >/dev/null; then
            return 1
        fi
        sleep 5
    done
    return 1
}

main() {
    cd "$(dirname "$0")/.." || exit 1
    REPO="$(pwd)"
    CONFIG="${1:-configs/pilot.yaml}"
    mkdir -p logs
    local LOG="logs/onstart_${STAMP}.log"
    exec > >(tee -a "$LOG") 2>&1
    log "Start przygotowania instancji: repo $REPO, config $CONFIG"
    log "Commit: $(git log --oneline -1 2>/dev/null)"

    local start_vllm=1 start_proxy=1
    tmux has-session -t vllm 2>/dev/null && start_vllm=0 && log "Sesja tmux 'vllm' już działa: nie ruszam vLLM"
    tmux has-session -t proxy 2>/dev/null && start_proxy=0 && log "Sesja tmux 'proxy' już działa: nie ruszam proxy"

    if ((start_vllm)); then
        log "1/4 Zatrzymuję vLLM z szablonu Vast.ai"
        stop_template_vllm
    fi

    log "2/4 Środowisko (scripts/setup_vastai.sh)"
    bash scripts/setup_vastai.sh || fail "setup_vastai.sh nie przeszedł"

    local urls vllm_url proxy_url
    urls="$(uv run --frozen python -c "
from bench.config import load_config
c = load_config('$CONFIG')
print(c.vllm_base_url + '/models', f'http://{c.endpoints.host}:{c.endpoints.proxy_port}/health')
")" || fail "nie mogę wczytać $CONFIG"
    read -r vllm_url proxy_url <<<"$urls"

    log "3/4 Start serwerów w tmux"
    local env_cmd="export PATH='$PATH' HF_HOME='$HF_HOME' PYTHONUNBUFFERED=1; unset VIRTUAL_ENV; cd '$REPO'"
    if ((start_vllm)); then
        tmux new-session -d -s vllm -c "$REPO" \
            "$env_cmd; bash scripts/start_vllm.sh '$CONFIG'; echo; echo '!! vLLM zakończył działanie (komunikat wyżej)'; exec bash"
        log "vLLM: sesja tmux 'vllm' (log: logs/vllm_*.log)"
    fi
    if ((start_proxy)); then
        tmux new-session -d -s proxy -c "$REPO" \
            "$env_cmd; uv run --frozen python -m bench.proxy '$CONFIG' 2>&1 | tee logs/proxy_${STAMP}.log; echo; echo '!! proxy zakończyło działanie'; exec bash"
        log "proxy: sesja tmux 'proxy' (log: logs/proxy_${STAMP}.log)"
    fi

    log "4/4 Czekam na vLLM ($vllm_url; pierwsze pobranie wag może potrwać)"
    if ! wait_url "$vllm_url" "$VLLM_READY_TIMEOUT_S" "vllm serve|scripts/start_vllm.sh"; then
        fail "vLLM nie odpowiada; zobacz: tmux attach -t vllm"
    fi
    wait_url "$proxy_url" 120 "bench.proxy" || fail "proxy nie odpowiada; zobacz: tmux attach -t proxy"

    local conc
    conc="$(ls -t logs/vllm_*.log 2>/dev/null | head -1 | xargs -r grep -h "Maximum concurrency" | tail -1)"
    log "${conc:-(brak linii Maximum concurrency w logu vLLM)}"
    log "GOTOWE: vLLM $vllm_url, proxy $proxy_url"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi
