# Projekt: porównanie frameworków agentowych dla mniejszych modeli językowych uruchamianych lokalnie

## Kontekst
- Przedmiot: Projekt badawczy. Zespół: Jakub Cholewiński, Sebastian Hetel. Opiekun: dr inż. Piotr Pałka.
- Plan badań przedstawiony 09.11.2026, szablon artykułu (IMRAD) wypełniony. Kodu jeszcze nie ma, więc zaczynamy od pilotażu.
- Harmonogram: listopad 2026: środowisko, pilotaż, implementacja; grudzień 2026: eksperymenty, analiza, raport.
- Tytuł roboczy: "Porównanie frameworków agentowych dla mniejszych modeli językowych uruchamianych lokalnie".

## Cel
Ustalić, czy i na ile wybór frameworka (i rodzaj orkiestracji) wpływa na poprawność, koszt i stabilność wyników systemu agentowego z mniejszym modelem uruchamianym lokalnie.

Luka badawcza: wcześniejsze porównania wykonano na dużych modelach przez API (Rasheed i in. 2026, arXiv:2604.16646: 22 frameworki, zbliżona dokładność, słabsze przegrywają przez błędy orkiestracji; Lwin i Kumar 2026, arXiv:2605.09894: orkiestracja jawna ma podobną poprawność co delegowana i zużywa do 3,5x mniej tokenów). Zespół z poprzedniego semestru dostał 100% na HumanEval we wszystkich wariantach, dlatego bierzemy trudniejszy zbiór: LiveCodeBench.

Hipotezy (do weryfikacji):
- H1, orkiestracja jawna: poprawność zbliżona między frameworkami, różnice w tokenach i czasie.
- H2, orkiestracja delegowana: implementacja frameworka ma większy wpływ, zwłaszcza na stabilność i koszt.

## Ustalone decyzje

### Stałe
- Jeden model: Qwen3.8-27B, kwantyzacja 4-bit: `RedHatAI/Qwen3.8-27B-INT4` (W4A16, AWQ + GPTQ, compressed-tensors; pliki ~19,5 GB, bo embeddingi, `lm_head` i część wizyjna są w 16 bitach). Qwen nie wydał oficjalnej wersji 4-bit; NVFP4 odpada (natywnie tylko Blackwell). Rozmiar modelu nie jest przedmiotem badania.
  - Test mniejszego modelu (pomysł z 17.12.2026, do decyzji, nie zmienia jeszcze ustalenia): w pilotażu 27B dwa przebiegi skończyły się timeoutem, a generowanie (~35 tok/s) ogranicza przepustowość pamięci GPU. Wariant `configs/pilot_9b.yaml`: `Intel/Qwen3.5-9B-int4-AutoRound` (Qwen3.8 nie ma mniejszego oficjalnego modelu; ta sama architektura i parsery, int4 W4A16 jak 27B), kontekst 131072; reszta configu identyczna. Spodziewane ~2x szybsze generowanie i ~3x szybszy prefill. Jeśli na 6 zadaniach pilotażowych wyniki (poprawność, iteracje, błędy formatu) będą podobne do 27B, a czas wyraźnie krótszy, przechodzimy na 9B (do uzgodnienia z dr. Pałką). Odrzucone: Qwen3.6-35B-A3B (~23 GiB w 4 bitach), Qwen3.5-9B FP8 (mały zysk czasu).
- Architektura modelu jest hybrydowa: tylko 16 z 64 warstw ma klasyczną atencję (KV cache), 48 to atencja liniowa ze stałym stanem. KV cache w FP8 to ~32 KiB/token, więc nawet ~2 GB wolnego VRAM daje dziesiątki tysięcy tokenów. Model jest multimodalny; część wizyjną wyłączamy (`--language-model-only`).
- Serwowanie przez vLLM 0.34.0 (model wymaga ≥ 0.17.0; obraz `vllm/vllm-openai:v0.34.0` jest na CUDA 13.0, więc instancja musi mieć sterownik NVIDIA ≥ 580; wymagania instancji w README) z API zgodnym z OpenAI. Wszystkie frameworki łączą się z tym samym endpointem. Parametry serwera są w `configs/pilot.yaml` (sekcja `vllm`), komendę buduje `bench/vllm_server.py`, start: `scripts/start_vllm.sh`.
- GPU: zmiana z RTX 4090 na **RTX 3090** (24 GB, Ampere; dużo tańsza na Vast.ai). Decyzja z 28.11.2026: test kroku 2 robimy na 3090; jeśli wypadnie dobrze, całe badanie idzie na 3090 (do przekazania dr. Pałce, bo plan badań zakładał 4090). Według dokumentacji vLLM 0.34.0 W4A16 (Marlin) i KV cache FP8 działają na Ampere. Spodziewane: generowanie nieco wolniejsze niż na 4090, prefill ~2x wolniejszy, więc limit czasu przebiegu dobieramy po pomiarze. Po wagach zostaje mało pamięci (do zmierzenia w kroku 2), przebiegi idą po kolei.
- Sprzęt a metryka czasu: wszystkie konfiguracje eksperymentu głównego na tym samym typie GPU, najlepiej na jednej instancji albo z przeplatanymi konfiguracjami (instancje różnią się CPU, a to wpływa na piaskownicę). Nie mieszać typów GPU między pilotażem a eksperymentem głównym.
- Pamięć: crash grozi tylko przy starcie serwera (OOM przy CUDA graphs; ratunek: mniejsze `max_num_seqs`, a w ostateczności `enforce_eager`, wolniejsze). W trakcie pracy KV cache jest zarezerwowany z góry; zbyt długa rozmowa daje błąd 400 dla jednego zapytania. Taki przebieg zapisujemy jako status `context_overflow` (wynik konfiguracji, jak `timeout`). Ustawienia serwera są stałe przez cały eksperyment i zapisywane z wynikami.
- Infrastruktura: wszystko uruchamiamy na wynajętej instancji Vast.ai (vLLM, proxy, runner, piaskownica, ocena). Lokalnie (Mac) tylko piszemy kod; nic nie zakładamy o uruchamianiu lokalnym. Kod trafia na instancję przez git. Instancja Vast.ai sama jest kontenerem Dockera, więc piaskownica nie korzysta z Dockera. Start instancji: własny szablon (kopia szablonu vLLM od Vast.ai) z `scripts/onstart_vastai.sh` w polu On-start: zatrzymuje vLLM z szablonu, robi setup, startuje nasz vLLM i proxy w sesjach tmux `vllm` i `proxy` (opis w README).
- Środowisko Pythona: `uv` z lockfile'em (`uv.lock`), Python 3.12, wersje przypięte dokładnie (`==`) w `pyproject.toml`. Wszystkie frameworki mieszczą się w jednym środowisku (sprawdzone 23.11.2026), w najnowszych wersjach: langgraph 1.2.24, langchain-openai 1.8.5, crewai 1.15.44, agent-framework-core 1.26.0 (+ agent-framework-openai 1.18.2, agent-framework-orchestrations 1.4.2), google-adk 2.15.0, litellm 1.110.2. CrewAI ogranicza pydantic (<2.13), a frameworki ogranicza openai (<3), więc te dwa są niżej niż najnowsze. Z MAF instalujemy tylko core, openai i orchestrations, nie metapakiet `agent-framework` (ciągnie ~30 integracji, głównie bety). vLLM ma osobne środowisko na instancji (krok 2). Zmiana zależności: `uv add --no-sync --bounds exact <pakiet>`, na instancji `uv sync --frozen`.
- Te same role, prompty i narzędzia we wszystkich konfiguracjach. Limit 3 iteracji poprawek.
- Tryb myślenia modelu: **wyłączony** (decyzja 18.12.2026 po teście na 9B, gałąź `pilot-thinking`; stały we wszystkich konfiguracjach). Z myśleniem: poprawne 9/16 wobec 10/16 bez myślenia na zadaniach easy i medium, przebiegi średnio ~2x dłuższe (444 s wobec 225 s; easy 415 s wobec 174 s), 7 timeoutów zamiast 2; w 7 z 16 przebiegów model doszedł w jakiejś odpowiedzi do końca `max_tokens` (16384). Na pustą treść CrewAI reaguje `framework_error` (`EmptyLLMResponseError`). Zamiast myślenia usuwamy przyczyny porażek z pilotażu bez myślenia: `max_tokens` 8192 zamiast 4096 (ucinanie) i limit wywołań narzędzi na turę (pętle). Ustawiany po stronie serwera (`--default-chat-template-kwargs '{"enable_thinking": false}'`), więc frameworki nie muszą go przekazywać. Proxy zapisuje długość myślenia (`reasoning_chars`), gdyby tryb wrócił (np. z ograniczonym budżetem dla 27B).
- Sampling: zalecenia Qwen3.8 dla trybu bez myślenia (temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5; w karcie Qwen3.5-9B takie same). `max_tokens` 8192 (do 18.12.2026: 4096). vLLM startuje z `--generation-config vllm`, żeby domyślne wartości z modelu nie wpływały na wyniki.
- Temperatura: w pilotażu nieistotna; ustalamy ją sami przed eksperymentem głównym (3 powtórzenia na 3 seedach).
- Bez testów w języku polskim. Bez wariantu bazowego w czystym Pythonie.

### Architektura (identyczna w każdym frameworku)
- Koordynator: planuje zadanie i zleca pracę Wykonawcy.
- Wykonawca: pisze program i sam sprawdza go na przykładach z treści. Narzędzia: `run_python`, `run_tests`.
- Weryfikator (wariant roboczy, sens sprawdzamy w pilotażu): niezależnie od Wykonawcy sprawdza program i zwraca werdykt w JSON (schemat do ustalenia, np. `{"verdict": "pass" | "fail", "feedback": "..."}`). Ma te same narzędzia co Wykonawca (`run_python`, `run_tests`); nie wierzy Wykonawcy na słowo, uruchamia wszystko sam. Robi trzy rzeczy:
  1. Przykłady z treści (`public_test_cases`): uruchamia i porównuje z oczekiwanym wyjściem (wynik pewny).
  2. Testy odporności: sam tworzy wejścia (przypadki brzegowe, maksymalny rozmiar danych; duże wejścia generuje skryptem przez `run_python`). Sprawdza tylko, czy program się nie wywraca, mieści w limicie czasu i ma poprawny format wyjścia. NIE podaje oczekiwanego wyjścia (unikamy fałszywych `fail` z błędnie wyliczonych wyników).
  3. Przegląd „z grubsza poprawny”: czyta kod względem treści (złożoność vs ograniczenia, przypadki szczególne z treści).
  - `fail` z twardych powodów: błąd na przykładzie, wywrotka, przekroczony czas. Z przeglądu `fail` tylko przy wskazaniu konkretnego problemu (np. O(n²) przy n = 2·10⁵), nie z ogólnych wątpliwości.
  - Świadome ograniczenie: Weryfikator nie wykryje złej odpowiedzi w przypadku brzegowym, gdy program działa, ale liczy źle.
  - Weryfikator NIE poprawia kodu (decyzja 30.11.2026, jak w TeamBench): opisuje problem, poprawkę robi Wykonawca. Egzekwowane jednakowo we wszystkich konfiguracjach: zakaz w prompcie, schemat werdyktu bez pola na kod, program końcowy zawsze od Wykonawcy; werdykt z kodem w `feedback` liczymy jako naruszenie roli (metryka), bez wycinania (wycinanie działałoby tylko w orkiestracji jawnej).
  - Inspiracja: AgentCoder (arXiv:2312.13010, niezależny projektant testów). Odrzucone: same przykłady z treści (Weryfikator dublowałby Wykonawcę) i własne testy z oczekiwanym wyjściem (ryzyko błędnych wyników, por. Reflexion arXiv:2303.11366, MapCoder ACL 2024).
- Werdykt `pass` kończy przebieg, `fail` oznacza poprawkę; maksymalnie 3 iteracje.
- Iteracja = jedno przekazanie kodu Wykonawcy do Weryfikatora. Liczymy ją sami z logów przebiegu, nie z liczników frameworka.
- Twarde limity na przebieg (konfigurowalne): limit czasu na start 10 min (rozważamy 5 min) i maksymalna liczba zapytań do modelu. Przekroczenie zapisujemy jako status `timeout` (wynik konfiguracji, nie awaria infrastruktury); przekroczenie limitu zapytań jako `llm_call_limit`. Do tego limit wywołań narzędzi na turę agenta (`limits.max_tool_calls_per_turn`: 15, od 18.12.2026; tura Wykonawcy kończy się zgłoszeniem programu, Weryfikatora werdyktem). Ponad limit narzędzie nie uruchamia kodu, tylko prosi o odpowiedź (`call_limit` w `ToolLog`, metryka `tool_call_limit`); egzekwują go nasze narzędzia (`ToolBudget` w `bench/tools.py`, zerowanie w `RunContext`), więc działa jednakowo we wszystkich frameworkach.
- Agenci widzą tylko testy publiczne. Ukryte testy służą wyłącznie do oceny końcowej.

### Konfiguracje
| # | Framework | Tryb | Orkiestracja |
|---|-----------|------|--------------|
| 1 | LangGraph | graf stanów | jawna (kod steruje) |
| 2 | Microsoft Agent Framework | workflow | jawna |
| 3 | CrewAI | proces hierarchiczny | delegowana (model-menedżer steruje) |
| 4 | Microsoft Agent Framework | magentic | delegowana |
| 5 | Google ADK | opcjonalnie, decyzja po pilotażu | delegowana |

Microsoft Agent Framework w dwóch trybach to porównanie kontrolne: ten sam framework, inny sposób sterowania.

### Zadania
- LiveCodeBench, poziomy easy / medium / hard. Źródło: plik najnowszego wydania (release_v6, `test6.jsonl`, rewizja przypięta w configu): 175 zadań z 01–04.2025, AtCoder (stdin) i LeetCode (funkcyjne), bez Codeforces. Pula do badania głównego: medium 52, hard 80.
- Obsługujemy oba typy zadań (stdin i funkcyjne LeetCode), bo samo stdin oznaczałoby samo AtCoder. Losowanie warstwowe po (poziom, platforma) ze stałym seedem (`python -m bench.tasks select`).
- Zadania pilotażowe (`data/pilot_tasks.json`, seed 2026, po jednym na poziom i platformę): easy `abc388_b`, `3773`; medium `abc398_b`, `3776`; hard `arc191_d`, `3696`.
- Badanie główne: 15 zadań na poziom medium i hard. Poziom easy dołączamy tylko wtedy, gdy medium i hard okażą się za trudne. (Pilotaż 9B bez myślenia: hard 0/8 we wszystkich konfiguracjach; czy badanie główne zostaje przy medium + hard, czy przechodzi na easy + medium, do decyzji po pilotażu z myśleniem i do uzgodnienia z dr. Pałką.)
- Nie filtrujemy zadań po dacie ani pod kątem tego, czy model je widział. Badamy system wieloagentowy (przepływ informacji, orkiestrację), a nie wiedzę modelu.
- 3 powtórzenia każdego zadania w każdej konfiguracji: 4–5 konfiguracji × 30 zadań × 3 = 360–450 przebiegów.

### Metryki (na przebieg)
- Poprawność: czy program końcowy przechodzi wszystkie ukryte testy.
- Stabilność (powtarzalność): czy wynik tego samego zadania jest zgodny w 3 powtórzeniach.
- Tokeny (prompt i completion) oraz czas na zadanie.
- Liczba iteracji poprawek.
- Błędy wywołań narzędzi i błędy formatu JSON.
- Trafność werdyktów Weryfikatora względem ukrytych testów (macierz: `pass`/`fail` Weryfikatora × poprawny/niepoprawny program), dla każdego werdyktu w przebiegu.

### Ryzyka
- Google ADK jest projektowany pod Gemini. Tłumaczenie na format OpenAI może psuć JSON i wywołania narzędzi. Testujemy to w pilotażu; jeśli nie zadziała, ADK wypada (to też jest wynik).
- VRAM: ograniczamy kontekst i liczbę równoległych przebiegów.
- Za trudne zadania: oceniamy w pilotażu, ewentualnie dodajemy poziom easy.
- Frameworki delegowane mają wbudowane prompty, których nie wyrównamy: analizujemy logi i opisujemy to w ograniczeniach.

## OBECNY ETAP: PILOTAŻ

### Cele pilotażu
1. Uruchomić vLLM z modelem i sprawdzić, że tool calling działa (zużycie VRAM, długość kontekstu).
2. Zbudować wspólne elementy (runner, piaskownica, narzędzia, ocena, logowanie metryk) i 4–5 konfiguracji.
3. Sprawdzić, czy każdy framework poprawnie wywołuje narzędzia z modelem lokalnym i utrzymuje format JSON.
4. Zmierzyć czas przebiegu i na tej podstawie oszacować czas eksperymentu głównego.
5. Ocenić trudność poziomów: czy medium i hard nie dają wyników bliskich 0%.
6. Zdecydować, czy Google ADK zostaje w badaniu.
7. Sprawdzić, czy wariant Weryfikatora ma sens: jak często jego werdykt jest błędny względem ukrytych testów i czy pętla poprawek w ogóle się uruchamia.

### Zakres
- 2 zadania na poziom (easy, medium, hard), razem 6 zadań. Zadania z pilotażu mogą wejść do próby głównej.
- 1 przebieg na konfigurację; opcjonalnie 3, żeby zobaczyć rozrzut.

### Kryteria zakończenia pilotażu
- Każda konfiguracja przechodzi przez 6 zadań bez awarii infrastruktury.
- Każdy przebieg ma zapisane wszystkie metryki.
- Podjęte decyzje: ADK tak/nie, poziom easy tak/nie, długość kontekstu, tryb myślenia modelu, limit czasu przebiegu, realny czas eksperymentu głównego. (Temperatura dopiero przed eksperymentem głównym.)
- Analizą statystyczną zajmujemy się dopiero w kolejnym etapie.

## Propozycje techniczne (do sprawdzenia, jeszcze NIE ustalone)
- **LiveCodeBench (krok 3, USTALONE):** `livecodebench/code_generation_lite` z Hugging Face, rewizja `0fe84c3`. Testy prywatne są zapisane jako pickle (base64 + zlib), więc dekodujemy je unpicklerem, który dopuszcza tylko proste typy (pickle może wykonać dowolny kod). Agenci dostają `AgentTask` bez testów prywatnych; pełny `Task` widzi tylko ocena.
- **Ocena (krok 3, USTALONE):** jak w LiveCodeBench (`lcb_runner/evaluation/testing_util.py`, commit 28fef95): testy publiczne + prywatne, 6 s na test, stop na pierwszym błędzie, to samo porównanie wyjścia (stdin: linie po `strip`, dosłownie albo jako liczby `Decimal`; funkcyjne: `==` po `json.loads`, krotka = lista) i ten sam prelude importów (`from math import *`, `List` itd.). Różnica: program działa w osobnym procesie z prawdziwym stdin, jak u sędziego. Kontrola `scripts/check_grader.py` (29.11.2026, lokalnie): rozwiązania wzorcowe (`data/reference/`) 5/5 `pass` na wszystkich testach; zła odpowiedź, błąd składni i brak kodu dają właściwe werdykty; wolny brute force do `arc191_d` zalicza 12 małych testów i dostaje `timeout`. Ocena jednego programu trwa 3–6 s (`3696`: 10 s na 43 testy, ~0,25 s na test). Powtórzone na instancji (30.11.2026, Linux, limit pamięci 1024 MB egzekwowany): 24/24 werdykty zgodne, te same liczby zaliczonych testów.
- **vLLM:** `--tool-call-parser qwen3_coder` (w 0.34.0 `qwen3_xml` to alias tej samej klasy), `--reasoning-parser qwen3`. Do zmierzenia w kroku 2: maksymalny `--max-model-len`, zużycie VRAM, czy start nie pada przy CUDA graphs. `scripts/check_vllm.py` sprawdza tryb myślenia zgodnie z configiem (test `thinking`); z włączonym myśleniem sprawdzone 18.12.2026 na 9B: wszystko 3/3.
- **Pomiar vLLM (28.11.2026, RTX 3090, vLLM 0.34.0, max_model_len 32768):** wszystkie testy `check_vllm.py` 100% (myślenie wyłączone, tool calling, JSON z promptu i ze schematu, kontekst 29k, błąd 400 po przekroczeniu). Wagi 16,7 GiB, KV cache 4,55 GiB = 81 313 tokenów, CUDA graphs działają (`enforce_eager` niepotrzebne). Prefill ~1150 tok/s, generowanie ~33–37 tok/s (jedno zapytanie). Weryfikator w teście JSON trafnie dał `fail` dla błędnego programu. Komunikat przy przekroczeniu: `Error code: 400 - ... maximum context length is <N> tokens` (runner rozpoznaje po nim `context_overflow`). Po pomiarze `max_model_len` podniesiony do 65536 bez osobnego testu (pula 81k > 65k; vLLM sprawdza to przy starcie i odmówiłby startu, gdyby się nie mieściło). Start z 65536 potwierdzony 30.11.2026 na innej instancji RTX 3090 (sterownik 615): pula KV cache 93 423 tokeny, „Maximum concurrency for 65,536 tokens per request: 1.43x”. Wielkość puli zależy od instancji (przy tych samych ustawieniach), a wpływa na prefix cache, a więc na czas: kolejny powód, żeby eksperyment główny robić na jednej instancji.
- **Seedy:** przy stałym seedzie vLLM daje identyczne odpowiedzi (5/5 powtórzeń co do tokena). W eksperymencie głównym każde z 3 powtórzeń musi dostać inny seed, inaczej stabilność wyjdzie sztucznie 100%. Frameworki nie zawsze przekazują seed, więc wstawia go proxy (seed przebiegu z runnera).
- **Prefix caching:** vLLM ma go włączonego; w rozmowach agentów historia jest wysyłana od nowa, więc cache mocno wpływa na czas. vLLM startuje z `--enable-prompt-tokens-details`, więc proxy zapisuje `cached_tokens` dla każdego zapytania (trafienia cache osobno dla każdego przebiegu i konfiguracji).
- **Proxy (krok 4, USTALONE, `bench/proxy.py`):** tokeny i czas liczymy jednolicie w proxy przed vLLM, a nie licznikami frameworków. `run_id` jest w ścieżce adresu (`base_url = http://<proxy>/run/<run_id>/v1`), więc żaden framework nie wymaga zmian. Runner rejestruje przebieg z seedem (`ProxyClient.register`), a na końcu odbiera podsumowanie. W każdym zapytaniu proxy:
  - nadpisuje sampling wartościami z configu (temperature, top_p, top_k, presence_penalty, max_tokens, seed przebiegu; frequency/repetition penalty, min_p i n na wartości neutralne) i zapisuje, co framework wysłał inaczej (`overridden`);
  - przepuszcza streaming i dopisuje `stream_options.include_usage`;
  - po `limits.max_llm_calls` zwraca 400 `llm_call_limit` (400, bo klient OpenAI nie ponawia go automatycznie);
  - zapisuje wiersz do `results/proxy/<run_id>.jsonl`: tokeny (w tym z cache), czas, czas do pierwszego tokena, `finish_reason`, przekroczenie kontekstu, wywołania narzędzi sprawdzone względem schematu z zapytania (nieznane narzędzie, zły JSON, brak wymaganego lub nieznany argument) i wywołania, których parser vLLM nie rozpoznał (znaczniki `<tool_call>` w treści). W pilotażu także pełne zapytania i odpowiedzi (`proxy.log_bodies`), żeby przeanalizować wbudowane prompty frameworków.
  - Uwaga: vLLM odrzuca zapytanie, gdy prompt + `max_tokens` (8192) > `max_model_len`, więc praktyczny limit promptu to ~57k tokenów dla 27B (65536) i ~123k dla 9B (131072); przekroczenie to też `context_overflow`.
- **Piaskownica (krok 4, USTALONE, `bench/sandbox.py`):** osobny proces Pythona na każde uruchomienie, katalog tymczasowy jako katalog roboczy i HOME, czyste środowisko (`PYTHONHASHSEED=0`, wątki BLAS = 1), limit czasu ściany (zabicie całej grupy procesów), CPU, pamięci (RLIMIT_AS, 1024 MB), rozmiaru plików (64 MB; wyjście idzie do plików, nie do pamięci). Bez Dockera, bo instancja Vast.ai to już kontener. Świadome ograniczenie: to nie jest izolacja bezpieczeństwa (sieć i system plików są dostępne), tylko ochrona przed pętlą, zużyciem pamięci i zalaniem dysku.
- **Narzędzia agentów (krok 4, USTALONE, `bench/tools.py`):** `make_tools(task, cfg, log, agent)` zwraca zwykłe funkcje z jednym źródłem opisów i schematów (`tool_specs`), które każdy framework opakowuje po swojemu. Opisy narzędzi i odpowiedzi są po angielsku.
  - `run_python(code, stdin="", stdin_generator="")`: limit 10 s, zwraca status, kod wyjścia, czas, stdout i stderr (skrócone do 4000 znaków). `stdin_generator` to program, którego wyjście staje się wejściem `code`. Dzięki temu Weryfikator robi testy odporności na dużych danych, a samo wejście nie trafia do kontekstu modelu.
  - `run_tests(code)`: uruchamia wszystkie testy publiczne (bez zatrzymania na pierwszym błędzie) i podaje dla nich wejście, oczekiwane i otrzymane wyjście. Używa tego samego kodu co ocena końcowa (ten sam limit 6 s, porównanie i prelude), więc agent widzi to samo, co później ocena.
  - Każde wywołanie trafia do `ToolLog`: agent, narzędzie, czas, status, werdykty. Błędne argumenty są zapisywane jako `bad_arguments` i dostają komunikat zamiast wyjątku.
- **Testy:** `uv run pytest` (lokalnie i na instancji, bez GPU i bez zbioru): piaskownica, ocena, narzędzia, proxy z udawanym vLLM. Z prawdziwym modelem: `scripts/check_proxy.py` (nadpisanie samplingu, usage w streamingu, cache, limit zapytań, mini-pętla agenta z naszymi narzędziami na zadaniu `abc388_b`); na instancji (30.11.2026, prawdziwy vLLM) wszystko OK: nadpisanie samplingu, usage w zwykłej odpowiedzi i w streamingu, trafienia cache (0, 1600, 1600 tokenów w kolejnych zapytaniach), limit zapytań (400 `llm_call_limit`); w mini-pętli model rozwiązał `abc388_b` w 3 odpowiedziach z 2 wywołaniami narzędzi (16 s), program przechodzi ukryte testy.
- **Wspólny interfejs i runner (krok 5, USTALONE 30.11.2026, `bench/context.py`, `bench/runner.py`):** konfiguracja to moduł `frameworks/<nazwa>.py` z `run(ctx: RunContext) -> None`. `ctx` daje zadanie bez ukrytych testów, endpoint przebiegu (proxy), narzędzia dla agenta i limit iteracji; framework zgłasza zdarzenia `ctx.submission(...)` (program Wykonawcy do Weryfikatora), `ctx.verdict(...)` (werdykt; `invalid` = `fail`; iteracja = werdykt), opcjonalnie `ctx.final(...)`. Program końcowy = `final` albo ostatni zgłoszony program Wykonawcy.
  - Każdy przebieg w osobnym procesie; czas liczony od zaimportowania frameworka; po `limits.run_timeout_s` proces jest zabijany, a proxy przerywa jego zapytania do vLLM (`close`), żeby nie spowalniały kolejnego przebiegu. Przed każdym przebiegiem runner czeka, aż vLLM nic nie przetwarza.
  - Statusy: `completed`, `timeout`, `context_overflow`, `llm_call_limit`, `framework_error` (wyniki konfiguracji), `infra_error` (powtarzany przy `--resume`).
  - Metryki z dziennika zdarzeń, nie z liczników frameworka: iteracje, werdykty z trafnością (`program_correct` każdego ocenianego programu na ukrytych testach), błędy formatu JSON, naruszenia roli, wywołania narzędzi; tokeny i czas z proxy.
  - Kolejność: powtórzenie → zadanie → konfiguracje (przeplatanie); seed powtórzenia r = `generation.seed + r - 1`, ten sam dla wszystkich konfiguracji. Wyniki: `results/runs/<partia>/` (`meta.json` z configiem, commitem, wersjami pakietów, modelem i GPU; `runs.jsonl`; `events/`; `logs/`).
  - CLI: `python -m bench.runner <config> --frameworks a,b [--task-ids ...] [--reps N] [--resume <partia>]`. Testy: `tests/test_runner.py` (udawany framework, prawdziwe proxy, udawany vLLM).
- **Prompty ról (USTALONE 30.11.2026: źródło):** w jednym module (`bench/prompts.py`), importowane przez wszystkie implementacje. Nie projektujemy własnych: bierzemy opublikowane i zmieniamy minimalnie, tylko tam, gdzie wymaga tego nasza architektura (każda zmiana opisana w module). Treść zadania i format odpowiedzi: LiveCodeBench (`lcb_runner/prompts/code_generation.py`, MIT; komunikat systemowy i układ Question / Format / Answer). Role: TeamBench (arXiv:2605.07073, dodatek F.2, CC BY 4.0; Planner / Executor / Verifier = Koordynator / Wykonawca / Weryfikator). Zmiany: Wykonawca widzi pełną treść; Weryfikator ma narzędzia i robi nasze trzy sprawdzenia; werdykt w JSON zamiast `attestation.json`. Prompty zamrożone przed pilotażem, bez strojenia; w pilotażu poprawiamy najwyżej format (z zapisem zmiany). Lista zmian względem oryginału (P1–P2, E1–E6, V1–V5) jest w docstringu `bench/prompts.py`.
- **Werdykt i program końcowy (`bench/parsing.py`):** werdykt `{"verdict": "pass" | "fail", "feedback": "..."}`; format `ok` (sam poprawny JSON), `repaired` (dało się odczytać, ale z odstępstwem: blok ```json, tekst wokół, wielkie litery, brak `feedback`; liczony jako błąd formatu) albo `invalid` (brak werdyktu; błąd formatu, orkiestracja traktuje jak `fail`). `has_code`: kod w `feedback` (naruszenie roli). Program Wykonawcy = ostatni blok ``` w jego odpowiedzi.
- **Orkiestracja jawna (LangGraph, USTALONE 30.11.2026; ten sam przepływ w MAF workflow):** Koordynator: jedno zapytanie bez narzędzi, plan trafia do pierwszej wiadomości Wykonawcy. Wykonawca: jedna rozmowa przez cały przebieg (poprawka = nowa wiadomość z uwagami Weryfikatora), pętla model ↔ narzędzia aż do odpowiedzi bez wywołania narzędzia (= zgłoszenie programu). Weryfikator: nowa rozmowa w każdej iteracji (widzi treść i program, nie widzi rozmowy Wykonawcy ani poprzednich werdyktów). Zgłoszenie bez bloku kodu też idzie do Weryfikatora (pusty program, zużywa iterację). `recursion_limit` wysoko: liczbę zapytań ogranicza tylko proxy. Narzędzia przy złych argumentach (brak `code`, nieznany argument) zwracają komunikat i wpis `bad_arguments` zamiast wyjątku, niezależnie od frameworka.
  - Ujednolicenie LangGraph i MAF workflow (17.12.2026, gałąź `pilot-unify-small-model`): pętlę model ↔ narzędzia w obu wykonuje framework (LangGraph `ToolNode`, MAF agenci z function invocation), ale każde wywołanie trafia do wspólnej funkcji bez walidacji frameworka (LangGraph: schemat jako słownik; MAF: `FunctionTool` z wyłączonym `_prepare_arguments`). Zepsuty JSON argumentów: w obu narzędzie dostaje jedyny argument `raw` i odpowiada tym samym komunikatem (`bad_arguments`, `invalid_json`); LangGraph obsługuje w tym celu `invalid_tool_calls`, które `ToolNode` pomija. Nieznana nazwa narzędzia: komunikat frameworka (świadomie zostawione; proxy liczy takie wywołania jednakowo). Klient OpenAI z `max_retries=0` w obu. Wewnętrzne limity frameworków (recursion_limit, superkroki workflow, rundy function invocation, kolejne błędy) wysoko. Obie konfiguracje zgłaszają `framework_error`, gdy skończą bez werdyktu. Testy: `tests/test_explicit_workflows.py` (ten sam scenariusz dla obu: pętla poprawek, złe argumenty, zepsuty JSON i nieznane narzędzie, brak ponawiania).
- **MAF workflow:** `WorkflowBuilder` łączy trzy executory z agentami MAF (`Agent`: Koordynator bez narzędzi; Wykonawca z jedną `AgentSession` na cały przebieg; Weryfikator z nową sesją w każdej iteracji), `OpenAIChatCompletionClient` wysyła zapytania przez proxy. Pierwsza wersja (Sebastian, 07.12.2026) miała własną pętlę narzędzi z wyłączonym function invocation; zamienione na pętlę frameworka, jak `ToolNode` w LangGraph (szczegóły wyżej).
- **Konfiguracje delegowane (kod 18.12.2026, gałąź `pilot-delegated`; do przeglądu, NIE przetestowane z modelem):** `frameworks/crewai_hierarchical.py`, `frameworks/maf_magentic.py`, wspólne `frameworks/_delegated.py`.
  - Rolę Koordynatora pełni **wbudowany menedżer** frameworka z wbudowanymi promptami (CrewAI: „Crew Manager” z narzędziami delegowania; MAF: `StandardMagenticManager` z faktami, planem i JSON-owym „progress ledger”). Menedżer dostaje `manager_task()` = Question + Format z LiveCodeBench + `### Team process` (nasza architektura w kilku zdaniach). Wykonawca i Weryfikator mają te same prompty ról co w orkiestracji jawnej; do tego jednozdaniowe opisy ról dla menedżera (zmiany D1–D3 w `bench/prompts.py`).
  - Przepływ informacji zależy od frameworka (to badamy): w CrewAI każde zlecenie to nowe zadanie, a agent widzi tylko to, co menedżer przekazał; w magentic uczestnicy widzą wspólną rozmowę i mają jedną sesję przez cały przebieg.
  - Zdarzenia z obserwacji ról (CrewAI: nadpisane `Agent.execute_task`; MAF: middleware agenta). Zgłoszenie = program, który Weryfikator faktycznie dostał (ostatni blok kodu w tym, co widzi; pole `agent`: `executor` / `manager` (zmieniony kod) / `none`). Werdykt = tura Weryfikatora (iteracja). Program końcowy = ostatni program Wykonawcy (`ctx.final` po każdej jego turze), nie odpowiedź menedżera.
  - Limit iteracji: frameworki nie mają takiego ustawienia, więc egzekwuje go monitor (jednakowo w obu): po werdykcie, który wyczerpuje limit, wątek frameworka zostaje zatrzymany, a przebieg kończy się jako `completed`. `pass` przed limitem nie kończy przebiegu: zakończenie należy do menedżera. Przebieg bez żadnej weryfikacji też jest `completed` (0 iteracji).
  - Ujednolicenie: `max_retries=0`; wewnętrzne limity wysoko (CrewAI `max_iter` wszystkich agentów, także menedżera; magentic `max_round_count`/`max_reset_count` = None, `max_stall_count` domyślne 3, bo to próg ponownego planowania, nie limit); CrewAI bez pamięci, cache narzędzi, planowania, telemetrii i streszczania kontekstu (`respect_context_window=False`, żeby przekroczenie było `context_overflow`). Schemat naszych narzędzi wysyłany dokładnie jak w `bench/tools.py` (CrewAI domyślnie wysyła strict ze wszystkimi argumentami wymaganymi; podmieniamy), argumenty bez walidacji frameworka. W CrewAI zepsuty JSON argumentów i nieznane narzędzie obsługuje komunikat CrewAI przed narzędziem (proxy liczy je jednakowo; `bad_arguments` w `ToolLog` tego nie obejmie).
  - Testy: `tests/test_delegated_workflows.py` (udawany model odgrywa też obu menedżerów: pętla poprawek, schematy narzędzi, zatrzymanie po limicie iteracji, źródło programu).
- **Połączenie z vLLM:** LangGraph przez `ChatOpenAI(base_url=...)`, CrewAI przez LLM z prefiksem `openai/` i `base_url`, MAF przez klienta OpenAI z `base_url`, ADK przez `LiteLlm`. API frameworków szybko się zmienia, więc sprawdzać aktualną dokumentację i przypiąć wersje.

### Proponowana struktura repo
    agent-bench/
      CLAUDE.md
      configs/            # model, URL vLLM, limity, temperatura
      data/               # ID zadań pilotażowych i próby głównej
      bench/
        tasks.py          # ładowanie LiveCodeBench, wybór zadań
        sandbox.py        # uruchamianie kodu (+ sandbox_harness.py: proces potomny)
        grader.py         # porównanie wyjścia, run_tests i ocena na ukrytych testach
        tools.py          # narzędzia agentów run_python, run_tests
        prompts.py        # wspólne prompty ról (LiveCodeBench + TeamBench)
        parsing.py        # werdykt Weryfikatora, program z odpowiedzi Wykonawcy
        proxy.py          # logowanie tokenów i czasu przed vLLM, sampling, limit zapytań
        context.py        # RunContext: co runner daje frameworkowi, dziennik zdarzeń przebiegu
        runner.py         # CLI: przebiegi, limity, statusy, ocena, wyniki
      tests/              # pytest (bez GPU)
      frameworks/
        langgraph_explicit.py   # ✅ StateGraph: planner -> executor <-> tools -> submit -> verifier <-> tools -> judge
        maf_workflow.py         # ✅ WorkflowBuilder: planner -> executor -> verifier -> koniec lub poprawka
        _delegated.py           # wspólne dla delegowanych: zdarzenia z obserwacji ról, limit iteracji
        crewai_hierarchical.py  # ✅ (kod) Crew hierarchical: wbudowany menedżer -> Executor / Verifier
        maf_magentic.py         # ✅ (kod) MagenticBuilder: wbudowany menedżer -> Executor / Verifier
        adk_delegated.py
      results/            # JSONL z przebiegów
      analysis/

## Kolejność pracy
1. ✅ Szkielet repo i środowisko Pythona, z przypiętymi wersjami frameworków (`pyproject.toml`, `uv.lock`, `configs/pilot.yaml` + `bench/config.py`, `scripts/setup_vastai.sh`). Repo na GitHubie: `git@github.com:JCholewinski/agentic-framework-benchmark.git` (publiczne, świadomie: `git clone` na Vast.ai działa bez klucza; do `git push` z instancji potrzebny deploy key; współpracownicy: Jakub, Sebastian).
2. ✅ Skrypt startu vLLM i test tool callingu (`scripts/start_vllm.sh`, `bench/vllm_server.py`, `scripts/check_vllm.py`); pomiar na RTX 3090 w sekcji „Pomiar vLLM”.
3. ✅ Ładowanie LiveCodeBench (`bench/tasks.py`), wybór 6 zadań pilotażowych (`data/pilot_tasks.json`), ocena na ukrytych testach (`bench/grader.py`, kontrola `scripts/check_grader.py`, powtórzona na instancji 30.11.2026).
4. ✅ Piaskownica (`bench/sandbox.py`), narzędzia agentów (`bench/tools.py`), proxy (`bench/proxy.py`); testy jednostkowe i `scripts/check_proxy.py` z prawdziwym vLLM (30.11.2026).
5. W TOKU: ✅ prompty ról (`bench/prompts.py`), ✅ werdykt Weryfikatora (`bench/parsing.py`), ✅ runner (`bench/context.py`, `bench/runner.py`), ✅ LangGraph (`frameworks/langgraph_explicit.py`), ✅ MAF workflow (`frameworks/maf_workflow.py`), ujednolicone z LangGraph (gałąź `pilot-unify-small-model`). Obie konfiguracje mają wspólny test z symulowanym modelem. Pilotaż LangGraph na 27B (01.12.2026, `results/runs/20261201_003343_langgraph_explicit`): easy i medium AtCoder poprawne w 1 iteracji (56–117 s), `3776` i `arc191_d` timeout (Wykonawca testował przez 10 min i nie zgłosił programu), `3696` nie dokończone. Następnie: test 9B (`configs/pilot_9b.yaml`) dla obu konfiguracji. Następny przebieg na instancji: `onstart_vastai.sh` i runner z `--frameworks langgraph_explicit,maf_workflow` na 6 zadaniach pilotażowych. Pilotaż 9B obu jawnych w toku (18.12.2026, partia `20261218_001032_9b`). CrewAI hierarchical i MAF magentic: kod i test z symulowanym modelem (gałąź `pilot-delegated`), do uruchomienia na instancji. Pilotaż 9B wszystkich czterech konfiguracji bez myślenia zakończony 18.12.2026 (jawne po 3/6, delegowane po 2/6; magentic ani razu nie wywołał Weryfikatora). Następnie: pilotaż z włączonym myśleniem (gałąź `pilot-thinking`) tylko na zadaniach easy i medium (`--task-ids abc388_b,3773,abc398_b,3776`); hard pominięte (decyzja 18.12.2026: bez myślenia 0/8 we wszystkich konfiguracjach, a przebiegi trwały najdłużej). Limit czasu przebiegu bez zmian (600 s). Wynik (18.12.2026, partia `20261218_140310_9b-thinking`, 16 przebiegów): poprawne 9/16 wobec 10/16 bez myślenia na tych samych zadaniach; 7 timeoutów (wcześniej 2), średni czas 444 s wobec 225 s. 11 z 217 odpowiedzi uciętych na `max_tokens` (16384 tokeny ≈ 200 s na zapytanie). CrewAI: 2 przebiegi `framework_error` (`EmptyLLMResponseError`): `3776` po odpowiedziach uciętych w trakcie myślenia, `abc398_b` po pustej odpowiedzi bez ucięcia (przyczyna niesprawdzona). Pętli po 50+ wywołań narzędzi nie było (najdłuższa tura: 14), magentic dwa razy wywołał Weryfikatora. 3776 dalej nierozwiązane. Decyzja: myślenie wyłączone, `max_tokens` 8192, limit 15 wywołań narzędzi na turę (nie przetestowane z modelem). Uwaga do limitu: w pilotażu bez myślenia (easy i medium) 4 zakończone tury miały 16–21 wywołań, a pętle 28–59, więc 15 może uciąć też zwykłe testowanie; sprawdzić metrykę `tool_call_limit`. Następnie: pilotaż 9B wszystkich czterech konfiguracji na easy i medium z tymi ustawieniami. Do implementacji: ADK (opcjonalnie).
6. Przebieg pilotażu i tabela wyników (konfiguracja × zadanie: poprawność, tokeny, czas, iteracje, błędy).
