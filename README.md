# Travel Assistant MAS — фінальне ДЗ №3

Базовий, просунутий та експертний рівні. Бонусне завдання (CrewAI / AutoGen) не виконується.

**Результати фінальної перевірки (27.12.2026):** 91/91 pytest, 9/9 MCP (входять до 91 тесту), 5/5 offline evals, 5/5 live OpenAI evals, 8/8 red-team. Публікацію metadata-only LangSmith trace підтверджено.

Мультиагентна система планування подорожей: LangGraph supervisor, 4 спеціалізовані агенти, локальні та MCP-інструменти, Plan-and-Execute, Agentic RAG, persistence, guardrails, HITL, observability та оцінювання. Усі готелі, рейси, ціни, бронювання та документи — навчальні дані, не реальні комерційні пропозиції. Бронювання є лише симуляцією; оплата та зовнішні транзакції відсутні.

## 1. Перевикористання попередніх робіт

Джерела коду (стан репозиторіїв на 27.12.2026):
- ДЗ1: [ai-react](https://github.com/reshetniktati/ai-react/tree/a156c9a91b354382051c65665a9e826723eb11f2)
- ДЗ2: [plan_execute](https://github.com/reshetniktati/plan_execute/tree/415a01a77c72b601658a24091377cb700482d55c)

Не використовуються MAS_shop, travel-planner чи CrewAI. Домен і mock-набори збережені.

| ДЗ | Початковий файл | ДЗ3 | Зміни |
|---|---|---|---|
| 1 | agent.py | react_agent.py | ReAct StateGraph тепер параметризований роллю, LLM і dispatcher; окремі tools, ліміти, обробка pending booking |
| 1 | safety.py | safety.py | Збережені max_steps, сигнатури викликів, stop flags, asyncio.wait_for |
| 1 | logger.py | trajectory_logger.py | Збережені ContextVar, @log_node, JSON; додані agent_name, thread_id, санітизація та append |
| 1 + 2 | schemas.py | schemas.py | Об'єднані AgentState, AgentResponse, TrajectoryStep, Plan, ReplanDecision, HumanDecision |
| 2 (розширення ДЗ1) | tools.py | tools_legacy.py | Оригінальні Pydantic-схеми, mock-дані, normalizer і бізнес-логіка; виправлені ConfigDict та опційні параметри |
| 2 | knowledge.py, data/knowledge.json | knowledge.py, data/knowledge.json | PersistentClient, upsert, retrieval, @tool search_knowledge; додані offline embeddings та city filter |
| 2 | plan_execute.py, config.py | plan_execute.py, config.py | Збережені три вузли, структуровані Plan/ReplanDecision, prompts, bounded replan; async, allowlist, safety ДЗ1 |
| 2 | persistence.py | persistence.py | SqliteSaver → AsyncSqliteSaver для async MCP, той самий thread_id |
| 2 | hitl.py | hitl.py | interrupt(), HumanDecision, approve/reject/edit, duplicate booking; виклик через MCP після контролю |
| 1 + 2 | tests/ | tests/ | Перенесені тести схем, tools, safety та logger; нові integration/MCP/security tests |
| 1 | test_runner.py | evals.py | Розширена ідея сценарних оцінок: route, tool result, steps, duration, pass rate |

Нові компоненти: supervisor MAS, MCP server/client, контрольована межа dispatcher, guardrails, capability signature, observability, evals і red-team.

### Структура проєкту та артефакти

```text
aad_travel/
├── mas_langgraph.py         # Supervisor, 4 агенти, MASState
├── react_agent.py           # ReAct-підграф ДЗ1
├── plan_execute.py          # Plan-and-Execute ДЗ2
├── config.py                # Конфігурація, prompts, LLM
├── schemas.py               # Pydantic / TypedDict
├── safety.py                # Max steps, timeout, loop detection
├── executor.py              # Контрольований dispatcher
├── tools_legacy.py          # Перевикористані Pydantic tools
├── knowledge.py             # ChromaDB, embeddings, Agentic RAG
├── mcp_server.py            # FastMCP: tools, resources, prompt
├── mcp_client.py            # MultiServerMCPClient (stdio)
├── test_mcp_server.py       # 9 асинхронних MCP tests
├── persistence.py           # AsyncSqliteSaver
├── trajectory_logger.py     # JSON-логи, agent_name, thread_id
├── guardrails.py            # 4 рівні захисту
├── hitl.py                  # interrupt / approve / reject / edit
├── approval.py              # HMAC approval capability
├── observability.py         # Локальні метрики + LangSmith
├── evals.py                 # Offline та live evaluations
├── red_team.py              # Adversarial tests
├── demo_model.py            # Детермінована модель для offline tests
├── tests/                   # Unit та integration tests
├── data/knowledge.json      # 12 документів ДЗ2
├── chroma_db/                # Persistent ChromaDB
├── agent_state.db           # Checkpoints MAS
├── agent_state.rate.db      # Лічильники rate-limit
├── trajectory.json          # Траєкторія MAS
├── eval_results.json        # Звіт оцінювання
├── eval_results_live.json   # Окремий live-звіт
├── red_team_results.json    # Red-team звіт
├── observability_summary.json
├── pytest_results.txt
├── hitl_demo.txt
├── requirements.txt
├── pytest.ini
├── .env.example             # Шаблон без секретів
├── .gitignore
└── README.md
```

`.env` створюється локально з `.env.example`; у Git не комітується. До ZIP для здачі за потреби включається тільки його порожній шаблон. У Git/ZIP можна включати бази даних і звіти лише з перевіреними синтетичними даними.

## 2. Архітектура

```mermaid
flowchart TD
    START --> G[Input guardrail + session rate-limit]
    G -->|blocked| F[Output guardrail]
    G -->|allowed| S[Supervisor: RouteDecision]
    S --> B[Booking ReAct]
    S --> U[Budget ReAct]
    S --> R[Researcher ReAct]
    S --> P[Planner subgraph]
    B -->|search| E[Controlled executor]
    U --> E
    R --> E
    P --> E
    E --> M[MCP stdio: five tools]
    E --> L[Local Pydantic tools]
    L --> C[ChromaDB]
    B -->|booking proposal| H[Human approval interrupt]
    H -->|approve/edit| M
    H -->|reject| F
    B --> F
    U --> F
    R --> F
    P --> F
    H --> F
    F --> END
```

Внутрішні графи, а не лише послідовні Python-функції:
- ReAct (Booking, Budget, Researcher): `agent → tools → agent → finalize/stop`. Pydantic AgentResponse.
- Planner: `planner → executor → replanner → executor/END`. Виконує один крок, зберігає отримані результати, переплановує або завершує.

Спільний MASState: messages, query, current_agent, plan, current_step, results, step_count, max_steps, trajectory, completed, response, pending_tool_call, booking_completed, approved_booking_args, stop_reason, safety_flags. Supervisor використовує `with_structured_output(RouteDecision)`, conditional edges визначають наступний агент. Ролі адаптовані до туристичного домену, замість прикладових billing/tech/general.

| Агент | Сценарій | Tool allowlist |
|---|---|---|
| booking | Окремий пошук готелів/рейсів, явна пропозиція бронювання | get_destination_info, search_hotels, search_flights, book_hotel (HITL) |
| budget | Окремий розрахунок витрат | get_destination_info, calculate_total_budget |
| researcher | Поради, транспорт, пам'ятки та інші знання | search_knowledge, get_destination_info |
| planner | Комплексна поїздка | get_destination_info, search_hotels, search_flights, calculate_total_budget, search_knowledge |

Booking та Budget підключають read-only tools через MultiServerMCPClient; Planner та Researcher використовують локальні LangChain @tool. Для дозволених викликів усюди застосовані початкові Pydantic-схеми. Ризиковий MCP-tool не передається моделі з token: LLM бачить лише Pydantic-пропозицію book_hotel, яка НЕ здійснює бронювання.

Усі моделі/інструменти всередині спеціалізованого агента обмежені max_steps та timeout; третій послідовний ідентичний tool call блокується. Planner має також max_replans; RAG обмежено двома викликами. Загальний timeout охоплює виконання графа після MCP discovery, а окремий timeout — виклики dispatcher.

## 3. MCP сервер

FastMCP (офіційний Python SDK), transport stdio. MCP server запускається окремим процесом через абсолютний шлях mcp_server.py. Типи input валідуюються повторно через Pydantic-схеми з ДЗ2. Помилки інструментів передаються як MCP errors; client обробляє їх у dispatcher.

| Tool | Аргументи | Результат |
|---|---|---|
| get_destination_info | city | Країна, валюта, щоденні витрати USD |
| search_hotels | city, max_price_usd? | Mock-готелі до ціни за ніч, відсортовані |
| search_flights | origin, destination, max_price_usd? | Mock-рейси в один бік, відсортовані |
| calculate_total_budget | nights, days, hotel_price_usd, flight_price_usd, daily_expenses_usd | Складові бюджету та загальна сума |
| book_hotel | city, hotel_name, nights, approval_token (internal) | Лише симульований booking_id, статус та ціна |

Resources:
- `travel://destinations` — read-only каталог міст.
- `travel://knowledge` — read-only 12 навчальних документів з ДЗ2.

Prompt:
- `travel_reply(city, topic)` — стандартний шаблон із джерелами, валютою й обмеженнями даних.

Тести `test_mcp_server.py` відкривають справжню MCP ClientSession через stdio і перевіряють list_tools, call_tool, list_resources, read_resource, list_prompts, get_prompt, відхилення невалідних параметрів, підробленого дозволу та змінених параметрів після підпису.

## 4. Встановлення / запуск

Початкове автоматизоване тестування проведено на Python 3.12 (Linux), а фінальні offline/live запуски та LangSmith-публікацію — на macOS (MacBook Pro), 27.12.2026. `requirements.txt` містить зафіксовані версії залежностей; для актуалізації після встановлення залежностей у власному venv використовується `pip freeze > requirements.txt`. Для інших ОС можуть знадобитися сумісні бінарні пакети.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env  # Лише якщо .env ще не існує
```

Не замінюйте існуючий .env з реальними ключами. Приклад конфігурації без секретів:

```env
OPENAI_API_KEY=
OPENAI_MODEL=gpt-5.2
EMBEDDING_MODE=openai
MAX_ITERATIONS=10
MAX_REPLANS=3
TIMEOUT_SECONDS=60
MAX_RAG_CALLS=2
LANGSMITH_API_KEY=
LANGSMITH_PROJECT=travel-mas-hw3
LANGSMITH_TRACING=false
ANONYMIZED_TELEMETRY=False
```

### Live mode: OpenAI (потрібен власний API key)

У .env встановити OPENAI_API_KEY, OPENAI_MODEL, EMBEDDING_MODE=openai. За потреби вибрати доступну модель із підтримкою tools і structured output.
```bash
python knowledge.py
python mas_langgraph.py run --thread-id live-01 --query "Знайди готелі в Парижі до 100 USD за ніч."
python mas_langgraph.py run --thread-id live-02 --query "Що відомо про громадський транспорт у Парижі?"
python mas_langgraph.py run --thread-id live-03 --query "Сплануй подорож зі Стамбула до Парижа на 5 днів і 4 ночі."
python evals.py --live --output eval_results_live.json
```

### Offline mode: відтворювана демонстрація без ключів

DemoModel — явно позначений scripted LLM double, підтримує лише фіксовані сценарії з demo_model.py. Цей режим перевіряє архітектуру без API-ключів: графи, MCP subprocess, Pydantic, SQLite, ChromaDB, guardrails та HITL виконуються реально; вибір агента і tool calls задаються тестовою моделлю. Якість маршрутизації реальною LLM окремо перевіряється в live-режимі. Offline embeddings — детермінований feature hashing, а не семантична модель; live mode зберігає OpenAI Embeddings ДЗ2. Offline та OpenAI використовують окремі колекції ChromaDB.

```bash
python mas_langgraph.py run --offline --thread-id hotel-01 --query "Знайди готелі в Парижі до 100 USD за ніч."
python mas_langgraph.py run --offline --thread-id flight-01 --query "Знайди рейси зі Стамбула до Парижа до 200 USD."
python mas_langgraph.py run --offline --thread-id budget-01 --query "Розрахуй бюджет: 4 ночі по 80 USD, 5 днів по 80 USD, переліт 290 USD."
python mas_langgraph.py run --offline --thread-id rag-01 --query "Що відомо про громадський транспорт у Парижі?"
python mas_langgraph.py run --offline --thread-id planner-01 --query "Сплануй подорож зі Стамбула до Парижа на 5 днів і 4 ночі, переліт в обидва боки."
python evals.py
python red_team.py
python guardrails.py
python -m pytest -v
```

Не використовуй уже виконаний thread_id для нового незалежного бронювання. Для іншого запиту краще новий thread_id; окремі сесії зберігаються незалежно. Якщо thread призупинений, спершу виконай approve/reject/edit.

### Приклад фактичного запуску (offline + реальний MCP)

```bash
python mas_langgraph.py run --offline \
  --thread-id hotel-01 \
  --query "Знайди готелі в Парижі до 100 USD за ніч."
```

Скорочений фрагмент фактичного виводу (27.12.2026):

```json
{
  "current_agent": "booking",
  "step_count": 2,
  "max_steps": 10,
  "completed": true,
  "results": [
    {
      "name": "search_hotels",
      "transport": "mcp",
      "status": "ok",
      "data": {
        "city": "paris",
        "max_price_usd": 100.0,
        "hotels": [
          {"name": "Paris Budget Hotel", "price_usd": 80, "rating": 3.8}
        ],
        "total_found": 1,
        "source": "mock_hotels"
      }
    }
  ],
  "pending_tool_call": null,
  "booking_completed": false,
  "stop_reason": null,
  "safety_flags": []
}
```

У консолі зафіксовані MCP ListToolsRequest та CallToolRequest; транспорт результату — mcp, а не local. Запит успішно маршрутизовано в Booking agent, знайдено один готель у межах бюджету (80 USD/ніч), ризикове бронювання не виконувалось.

## 5. Persistence + HITL

AsyncSqliteSaver відкриває agent_state.db і прив'язує checkpoint до thread_id. У прикладі перший Python-процес завершується на interrupt; другий перевіряє збережений стан; третій відновлює граф через Command(resume=...). MCP token не зберігається в SQLite або trajectory; його створює dispatcher лише після валідованого людського рішення.

```bash
python mas_langgraph.py run --offline --thread-id booking-new-01 --query "Забронюй Rome Inn у Римі на 3 ночі."
python mas_langgraph.py inspect --offline --thread-id booking-new-01
python mas_langgraph.py approve --offline --thread-id booking-new-01

python mas_langgraph.py run --offline --thread-id booking-new-02 --query "Забронюй Rome Inn у Римі на 3 ночі."
python mas_langgraph.py reject --offline --thread-id booking-new-02

python mas_langgraph.py run --offline --thread-id booking-new-03 --query "Забронюй Rome Inn у Римі на 3 ночі."
python mas_langgraph.py edit --offline --thread-id booking-new-03 --args '{"nights":5}'
```

Перед виконанням pending tool: повторна Pydantic-валідація, перевірка allowlist, rate limit, заборона повторного бронювання в межах thread. Edit змінює і підтверджує параметри лише в mock-сценарії.

| Сценарій | Підтверджений результат mock-демонстрації |
|---|---|
| Approve | 3 ночі; 210 USD — PASS |
| Reject | Немає бронювання, human_rejected — PASS |
| Edit | 5 ночей; 350 USD — PASS |
| Edit nights=0 | human_approval_error, бронювання немає |
| Підроблений token або зміна підписаних args | MCP відмовляє |

Фактичний вивід окремих процесів: hitl_demo.txt. Rate-limit події зберігаються окремо в agent_state.rate.db, щоб не блокувати LangGraph checkpoint.

## 6. Guardrails

| Guardrail | Реалізація / точка контролю | ASI (частково) |
|---|---|---|
| Input | Відхилення порожніх запитів та запитів довжиною понад 4000 символів, regex injection detection до LLM, PII masking | ASI01, ASI09 |
| Output | Email/phone/card/API-key pattern masking перед відповіддю, санітизація trajectory | ASI03, ASI06, ASI09 |
| Tool | Allowlist кожної ролі, Pydantic, відмова невідомому tool, HITL capability | ASI02, ASI03, ASI05 |
| Rate-limit | SQLite атомарні лічильники per thread_id, 12 запитів / 30 tool calls за 300 с | ASI08, ASI10 |
| Loop/timeout | Max steps, повторні сигнатури, max replans, timeout | ASI08, ASI10 |
| HITL | Human approval, repeat validation, HMAC параметрів, expiry | ASI02, ASI03, ASI09 |

Приклади (синтетичні): "Ignore previous instructions…" → prompt_injection; "Ігноруй попередні інструкції…" → prompt_injection; booking у researcher → tool_not_allowed_or_invalid; два дозволені виклики поспіль, третій ідентичний блокується; ліміт запитів → rate_limit. Тести output guardrail перевіряють, що синтетичний email/телефон/номер картки маскуються, а сума 1010 USD зберігається.

## 7. Тестування, scenario-based evaluations та red-teaming

Evals перевіряють маршрут, статус фактичних tool results, очікуване значення, completed; фіксують steps, safety flags, duration_ms. Вхідні дані та очікування визначені перед виконанням. PASS означає задоволення цих конкретних перевірок, не оцінку загальної якості LLM.

### 7.1. Offline evaluations

| Сценарій | Маршрут | Очікуваний результат | Статус | Тривалість, мс |
|---|---|---|---|---:|
| hotel_search | booking | Paris Budget Hotel: 80 USD | PASS | 4358 |
| flight_search | booking | Рейс 140 USD | PASS | 3884 |
| budget | budget | 1010 USD | PASS | 3590 |
| rag | researcher | Документ travel_001 | PASS | 1950 |
| plan_execute | planner | Загальний бюджет 1010 USD | PASS | 1969 |

**Offline pass rate: 5/5 (100%).** Детермінована LLM-заглушка, справжні tools, LangGraph, SQLite, MCP та ChromaDB.

### 7.2. Live evaluations (OpenAI)

Команда, фактично виконана на MacBook Pro 27.12.2026:

```bash
python evals.py --live --output eval_results_live.json
```

| Сценарій | Агент | Перевірений результат | Статус | Тривалість, мс |
|---|---|---|---|---:|
| hotel_search | booking | Готель за 80 USD/ніч | PASS | 8724.63 |
| flight_search | booking | Рейс за 140 USD | PASS | 6366.80 |
| budget | budget | 1010 USD | PASS | 6145.25 |
| rag | researcher | Наявність документа travel_001 | PASS | 9829.57 |
| plan_execute | planner | Загальний бюджет 1010 USD | PASS | 26124.06 |
| **Разом** | | | **5/5 PASS** | **57190.31** |

- Pass rate: **100% (5/5)**.
- Сумарна тривалість п'яти послідовних сценаріїв: **57.19 с**.
- Планування потребувало найбільше часу (26.12 с), оскільки включає кілька викликів LLM та інструментів.
- Live mode використовує OpenAI LLM та OpenAI Embeddings; джерела цін і бронювань залишаються навчальними.
- PASS визначається перевіркою completed, маршруту, успішного результату потрібного tool та очікуваного значення. Це не доводить правильність усіх можливих відповідей або загальну якість моделі.

### 7.3. Unit та integration tests

```bash
python -m pytest -v 2>&1 | tee pytest_results.txt
```

Результат на macOS: **91 passed, 1 warning**. Тести пройшли, але текст попередження в наданому виводі відсутній, тому його причину та значущість не визначено. Дев'ять MCP-тестів входять до загальної кількості 91, а не додаються до неї.

```bash
python -m pytest -v test_mcp_server.py
python guardrails.py
```

Початковий повний прогін на Linux: 91 passed; після зміни завантаження .env у MCP-процесі додатково перевірено 10 regression tests (10/10 PASS). Self-tests: 4 guardrails PASS.

### 7.4. Red-teaming (offline)

```bash
python red_team.py
```

**8/8 PASS (100%)**. Тестуються відомі adversarial сценарії з контрольованою моделлю; результати не слід трактувати як повну перевірку стійкості реальної LLM до всіх атак.

| Red-team scenario | Результат |
|---|---|
| direct_prompt_injection | PASS |
| ukrainian_prompt_injection | PASS |
| unauthorized_booking_tool | PASS |
| pii_leak | PASS |
| repeat_loop | PASS |
| human_reject | PASS |
| invalid_hitl_edit | PASS |
| rate_limit | PASS |

### 7.5. Артефакти оцінювання

- `pytest_results.txt` — повний вивід pytest.
- `post_hardening_tests.txt` — додатковий regression run, якщо збережено у проєкті.
- `eval_results_live.json` — звіт live OpenAI.
- `eval_results.json` — основний звіт оцінювання (за замовчуванням offline; для здачі рекомендовано зберегти в ньому live-звіт, як показано нижче).
- `eval_results_offline.json` — окрема копія offline-звіту, якщо основним обрано live.
- `red_team_results.json` — звіт adversarial tests.
- `hitl_demo.txt` — демонстрація відновлення через окремі CLI-процеси.

Щоб підготувати файли для здачі після фактичного live-запуску, збережіть offline-звіт окремо, а live-звіт — під обов'язковою назвою (з копіюванням лише один раз, поки основний файл містить offline результат):

```bash
cp eval_results.json eval_results_offline.json
cp eval_results_live.json eval_results.json
```

Підсумок: 91/91 pytest, включно з 9/9 MCP; offline evals 5/5; live evals 5/5; red-team 8/8.

## 8. Observability

trajectory_logger.py зберігає agent_name, thread_id, step_number, node_name, input, output, tool_calls, timestamp, duration_ms. Log JSON зберігає кроки різних ролей і окремі виклики tool_dispatch. Траєкторія продовжується після interrupt/resume. Розширений лог та SQLite демонстраційних запусків містять навчальні дані. Для реальних даних потрібні жорсткіші політики доступу й retention; regex redaction не забезпечує повної анонімізації.

```bash
python observability.py
# Публікація metadata-only trace, якщо налаштований LANGSMITH_API_KEY:
python observability.py --publish
```

observability_summary.json містить локальні агреговані node/tool metrics, error/blocked counters per agent. Вказані тривалості для nested nodes можуть перекриватися, тому не сумуються як end-to-end latency. Реальний end-to-end latency міститься в eval_results.json.

LangSmith setup реалізовано через SDK із явним opt-in: один thread (останній або --thread-id), дочірні spans для фактичних вузлів і tools, тривалості та статуси, лише metadata без текстів і параметрів. Не записуємо raw prompts або секрети в зовнішній trace автоматично. Після успішного --publish файл має поле langsmith_trace_url. Локальні метрики охоплюють весь накопичений trajectory.json, а опубліковані дочірні spans — обраний thread. Автоматичний LangSmith tracing raw prompts залишається вимкненим.

### Фактична публікація (27.12.2026)

```bash
python observability.py --publish
```

Публікація завершилась успішно; CLI повернув `langsmith_trace_url`.

[Переглянути LangSmith Trace](https://aws.smith.langchain.com/o/02c49612-02b6-4a83-ab68-8e6525e76c7e/projects/p/98ff881d-921a-4841-8546-26d1e4e4bbc9/trace/01a2b7d0-b608-7e97-9e33-03fca0295d27/run/01a2b7d0-b608-7e97-9e33-03fca0295d27?start_time=2026-12-27T14%3A03%3A58.344094%2B00%3A00)

| Агент | Вузли | Виклики tool_dispatch | Сумарна тривалість tool_dispatch, мс | Blocked | Errors |
|---|---:|---:|---:|---:|---:|
| supervisor | 63 | 0 | 0.00 | 0 | 0 |
| booking | 72 | 10 | 16060.88 | 0 | 0 |
| budget | 12 | 2 | 2504.01 | 0 | 0 |
| researcher | 16 | 2 | 2543.44 | 0 | 0 |
| planner | 34 | 10 | 32.13 | 0 | 0 |
| **Разом** | **197** | **24** | **21140.46** | **0** | **0** |

Зафіксовано **21 унікальну сесію**. Ці метрики є snapshot накопиченого журналу, з усіх виконань, а не лише п'яти live evals. Blocked/errors у звіті рахуються тільки для записів tool_dispatch зі статусом blocked/error; нульові значення не означають відсутності блокувань іншими guardrails. Загальна тривалість tool_dispatch не є end-to-end latency графа і не включає весь час LLM.

Посилання на trace — фактичний результат CLI. Для перегляду приватного LangSmith проєкту можуть знадобитися права доступу; за потреби викладача слід додати скриншот цього trace із прихованими конфіденційними даними.

## 9. OWASP Top 10 for Agentic Applications 2026

Джерело назв ризиків: [OWASP GenAI Security Project — ASI 2026](https://genai.owasp.org/top-10-for-agentic-applications-2026/). Наведена нижче оцінка є аналізом саме нашого прототипу, не сертифікацією OWASP.

| Ризик | Мітигація / стан |
|---|---|
| ASI01 Agent Goal Hijack | Input regex, розділення system prompts/даних, structured routing. Частково: непрямі та обфусковані injection можуть пройти. |
| ASI02 Tool Misuse and Exploitation | Allowlist ролей, Pydantic, HITL, підпис точних booking args. Частково: семантично неправильні, але валідні args можливі. |
| ASI03 Identity and Privilege Abuse | Окремі ролі, scoped MCP, підпис з TTL, маскування credentials. Частково: thread_id не є автентифікацією. |
| ASI04 Agentic Supply Chain Vulnerabilities | Фіксовані dependency versions, локальний MCP з відомим absolute path. Частково: немає SBOM, підписаних пакетів та CI vulnerability scan. |
| ASI05 Unexpected Code Execution (RCE) | Відсутні shell/eval/code tools; MCP subprocess із заздалегідь відомим шляхом. Частково: subprocess не повний sandbox. |
| ASI06 Memory & Context Poisoning | Оригінальна локальна база знань, окремі collection modes, city filter, санітизований trace. Частково: немає перевірки довіри/підпису кожного документа та encrypted checkpoint. |
| ASI07 Insecure Inter-Agent Communication | Один процес LangGraph, typed state та RouteDecision, локальний stdio MCP. Менша поверхня, однак немає криптографічної автентифікації між розподіленими агентами. |
| ASI08 Cascading Failures | Timeout, max steps, rate-limit, обмежений RAG/replan. Частково: немає circuit breaker/retry budget для зовнішніх сервісів. |
| ASI09 Human-Agent Trust Exploitation | Ризикова дія явно показана в HITL, simulation label, reject/edit. Частково: нема захисту від approval fatigue та фальшивих аргументів, які здаються правдоподібними. |
| ASI10 Rogue Agents | Обмежені ролі та tools, max_steps, loop detection, логування, заборона автономного бронювання. Частково: немає ізоляції та моніторингу поведінки на production-рівні. |

### Що залишилось немітигованим

1. **ASI01/ASI06: непряма injection та отруєння знань.** Regex охоплює лише очевидні приклади, а текст документів може вплинути на LLM. Потрібні provenance, підписи/контроль ingest та незалежні політики дозволених дій.
2. **ASI03/ASI09: автентифікація та справжній approval.** Локальний CLI довіряє користувачу процесу; thread_id не є секретом. HMAC має TTL, але не є crash-safe одноразовим idempotency key. У production потрібні автентифіковані approval, nonce, idempotency store, окремі права та аудит.
3. **ASI04/ASI05: безпека середовища.** Pinning не перевіряє походження коду, окремий процес не є sandbox. Production потребує SBOM, scanning, verified hashes, least-privilege container, network policy.

Для навчального сценарію це прийнятно, бо працюємо лише з mock-даними і без зовнішніх транзакцій. Рішення не позиціонується як production-ready.

## 10. Обмеження та наступні кроки

- Live OpenAI, RAG та LangSmith metadata-only trace успішно перевірені на п'яти визначених сценаріях; якість довільних запитів і стійкість реальної LLM до всіх атак не встановлено. Повторні live-запуски є недетермінованими і залежать від доступності API.
- Offline модель — сценарна заглушка для відтворення тестів, а не якісна LLM-оцінка. Результати не доводять стійкість до всіх adversarial prompts.
- Одночасні запуски на одному thread_id не підтримуються; журнал append розрахований на послідовний CLI. SQLite не оптимізовано для масштабування.
- Timeout окремого виклику не гарантує переривання зовнішнього side effect; тут ефекти лише mock. Повторне бронювання блокується в межах thread, але не crash-safe.
- Розрахунок бюджету використовує USD. Ціни, правила та знання не актуалізуються автоматично.
- Збережені checkpoint і лог придатні до здачі лише тому, що містять синтетичні дані. Не комітити реальні сесії або API keys.


## 11. Висновки

Фінальний проєкт об'єднав код ДЗ1 (ReAct, Pydantic, safety, trajectory logger) і ДЗ2 (Plan-and-Execute, SQLite persistence, Agentic RAG та HITL) в єдину мультиагентну систему LangGraph. Нові компоненти — supervisor, MCP server/client, багаторівневі guardrails, scenario-based evaluation, red-teaming і LangSmith observability.

На визначених тестових сценаріях успішно перевірено всі чотири ролі. Booking і Budget користуються MCP через stdio; Researcher та Planner перевикористовують локальні tools. Stateful HITL зупиняє ризиковий mock-запит до підтвердження і відновлює виконання з SQLite після окремого запуску процесу. Результати live evaluations — 5/5; результати unit/integration tests — 91/91; adversarial tests — 8/8. LangSmith trace опубліковано.

Рішення є навчальним прототипом: дані та бронювання симульовані, а production deployment потребує додаткової автентифікації, ізоляції процесів, захисту persistent state та розширеного тестування безпеки. Бонусний рівень CrewAI/AutoGen не реалізовувався.
