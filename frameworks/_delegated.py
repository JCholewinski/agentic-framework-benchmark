"""Wspólne elementy konfiguracji delegowanych (CrewAI hierarchical, MAF magentic).

W orkiestracji delegowanej kolejność ról wybiera menedżer frameworka (model), więc zdarzenia przebiegu
zbieramy z obserwacji ról, a nie z kodu sterującego. Każda konfiguracja owija Wykonawcę i Weryfikatora
mechanizmem swojego frameworka (CrewAI: Agent.execute_task, MAF: middleware agenta) i woła DelegationMonitor:

- Wykonawca skończył turę: program = ostatni blok kodu w odpowiedzi. Każdy taki program zapisujemy jako
  program końcowy (ctx.final), bo program końcowy zawsze pochodzi od Wykonawcy (CLAUDE.md), także gdy
  menedżer w odpowiedzi końcowej przepisze go albo zmieni. Przy przekroczeniu czasu runner ma ostatni.
- Weryfikator zaczyna turę: zgłoszenie (ctx.submission) = program, który Weryfikator dostał, czyli ostatni
  blok kodu w tym, co widzi, który jest programem (menedżer dokleja też bloki z przykładowym wejściem i
  wyjściem; bez bloku z formatem odpowiedzi z treści zadania). Pole `agent` mówi, skąd
  program: `executor` (dokładnie program Wykonawcy), `manager` (inny kod, np. zmieniony przez menedżera),
  `none` (Weryfikator nie dostał programu; zgłoszenie bez kodu, jak w orkiestracji jawnej).
- Weryfikator skończył turę: werdykt (ctx.verdict); jedna tura Weryfikatora = jedna iteracja.

Limit iteracji: frameworki nie mają ustawienia „liczba weryfikacji”, więc egzekwujemy go tak samo w obu
konfiguracjach: po werdykcie, który wyczerpuje limit (jak w orkiestracji jawnej: także `pass`), przebieg się
kończy. Framework działa w osobnym wątku; po wyczerpaniu limitu wątek zostaje zatrzymany w miejscu (nie
wysyła już zapytań do modelu), a run() wraca normalnie (status `completed`). Proces przebiegu i tak kończy
się po run() przez os._exit (runner). Werdykt `pass` przed limitem nie kończy przebiegu: zakończenie należy
do menedżera (to cecha orkiestracji delegowanej).

Przebieg, w którym menedżer zakończy pracę bez żadnej weryfikacji, też jest `completed` (0 iteracji):
to decyzja menedżera, a nie awaria frameworka.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from bench.context import RunContext
from bench.parsing import _FENCE

HIGH_LIMIT = 10_000
PLACEHOLDER = "# YOUR CODE HERE"


def code_blocks(text: str | None) -> list[str]:
    """Treść wszystkich bloków ``` w tekście, po kolei (pary znaczników, jak bench.parsing.extract_code)."""
    if not text:
        return []
    lines = text.split("\n")
    fences = [i for i, line in enumerate(lines) if _FENCE.match(line)]
    return ["\n".join(lines[a + 1 : b]) for a, b in zip(fences[::2], fences[1::2], strict=False)]


class DelegationMonitor:
    def __init__(self, ctx: RunContext) -> None:
        self.ctx = ctx
        self.finished = threading.Event()   # framework skończył albo wyczerpano limit iteracji
        self.limit_reached = threading.Event()
        self._executor_programs: set[str] = set()
        starter = (ctx.task.starter_code or "").strip()
        self._format_blocks = {PLACEHOLDER, starter} - {""}
        # Po czym poznać program (a nie np. przykładowe wyjście) wśród bloków kodu w wiadomości menedżera.
        self._program_marks = ("class Solution",) if starter else ("input(", "stdin", "open(0")

    # --- Wykonawca ------------------------------------------------------------------------------
    def executor_done(self, text: str | None) -> str | None:
        blocks = [b for b in code_blocks(text) if b.strip()]
        code = blocks[-1] if blocks else None
        self.ctx.note("executor_turn", text=text, has_code=code is not None)
        if code is not None:
            self._executor_programs.add(code.strip())
            self.ctx.final(code=code)
        return code

    # --- Weryfikator ----------------------------------------------------------------------------
    def program_in(self, text: str | None) -> str | None:
        blocks = [b for b in code_blocks(text) if self._is_program(b)]
        return blocks[-1] if blocks else None

    def _is_program(self, block: str) -> bool:
        code = block.strip()
        if not code or code in self._format_blocks:
            return False
        return code in self._executor_programs or any(m in code for m in self._program_marks)

    def verifier_start(self, visible: str | None, *, log_text: str | None = None) -> str | None:
        """visible: wszystko, co Weryfikator widzi w tej turze (do odczytu programu); log_text: do logu."""
        code = self.program_in(visible)
        if code is None:
            source = "none"
        elif code.strip() in self._executor_programs:
            source = "executor"
        else:
            source = "manager"
        self.ctx.submission(log_text if log_text is not None else visible, code=code, agent=source)
        return code

    def verifier_done(self, text: str | None) -> bool:
        """Zapisuje werdykt; True = limit iteracji wyczerpany, framework ma się zatrzymać."""
        self.ctx.verdict(text)
        if self.ctx.iterations >= self.ctx.max_iterations:
            self.ctx.note("iteration_limit", iterations=self.ctx.iterations)
            self.limit_reached.set()
            self.finished.set()
            return True
        return False

    # --- uruchomienie frameworka ------------------------------------------------------------------
    def block_forever(self) -> None:
        """Zatrzymuje wątek frameworka po wyczerpaniu limitu (run() już wraca)."""
        threading.Event().wait()

    def run(self, target: Callable[[], Any]) -> Any:
        """Uruchamia framework w wątku; wraca po jego zakończeniu albo po wyczerpaniu limitu iteracji."""
        box: dict[str, Any] = {}

        def body() -> None:
            try:
                box["value"] = target()
            except BaseException as e:  # noqa: BLE001 (przekazujemy do runnera)
                box["error"] = e
            finally:
                self.finished.set()

        threading.Thread(target=body, name="framework", daemon=True).start()
        self.finished.wait()
        if self.limit_reached.is_set():
            return None
        if "error" in box:
            raise box["error"]
        return box.get("value")
