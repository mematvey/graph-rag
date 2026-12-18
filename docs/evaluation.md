# Оценка поиска, расхода и порядок защиты

Модуль `graph_rag.evaluation` сравнивает vector, GraphRAG и hybrid на одном split MultiHopRAG. Он использует индекс из [indexing.md](indexing.md) и результаты поиска из [retrieval.md](retrieval.md). Сравнительные таблицы и графики лежат в [docs/results](results/). Большие файлы хранятся в игнорируемом `data/evaluation`

Команды ниже запускаются из корня репозитория после merge `feat/retrieval`. Команды `prepare`, `score`, `generate` и `plot` работают без группы embeddings. Команде `demo` нужен живой поиск, поэтому ей нужна группа embeddings

```powershell
$index = 'data/index'
$retrieval = 'data/retrieval'
$evaluation = 'data/evaluation'
uv sync --locked --group embeddings
```

## 1. Split и эталон

```powershell
uv run python -m graph_rag.evaluation.cli prepare --questions data/raw/MultiHopRAG.json --documents $index/documents.jsonl --output-dir $evaluation --seed 42
```

| Файл | Содержимое |
|---|---|
| `queries.dev.jsonl`, `queries.test.jsonl` | Только `query_id` и `query`. Эти файлы передаются поиску |
| `gold.dev.jsonl`, `gold.test.jsonl` | `query_id`, `question_type`, `answer`, `gold_doc_ids`, `unmapped_evidence`, `gold_facts` (doc_id и смещения `body[start:end]` каждого evidence fact) |
| `split_manifest.json` | Ревизия, SHA-256 вопросов, документов, индекса и всех файлов, seed, counts, списки ID |
| `evidence_mapping.json` | Сопоставление evidence со статьями, запасные сопоставления по заголовку, несопоставленные ссылки |
| `generation_sample.json` | Фиксированная подвыборка test для генерации: 64 вопроса, по 16 каждого типа |
| `demo_sample.json` | 4 вопроса для защиты и критерий их выбора |

Протокол:

- `q:<row>` — номер строки в `MultiHopRAG.json`. Вопросы группируются по `casefold` и схлопнутым пробелам. Группа не может попасть в оба split
- split 20% dev / 80% test, seed 42, стратификация по четырём типам. Типы сортируются. Группы внутри типа упорядочиваются по первой строке и перемешиваются одним `random.Random(42)`. Это тот же алгоритм, что и в предварительном пилоте retrieval: получается 511 / 2045 вопросов и те же pilot ID
- evidence сопоставляется со статьёй по точному URL. Если URL не найден, используется заголовок, уникальный в корпусе. Такой случай попадает в отчёт вместе с исходной ссылкой. Несопоставленные ссылки остаются в знаменателе Recall. На ревизии `71ac0d0b` все 6084 evidence сопоставлены по URL. У 168 вопросов несколько evidence из одной статьи; в `gold_doc_ids` статья записывается один раз
- все 6084 предложения evidence `fact` дословно находятся в тексте своих статей. Их смещения хранятся в gold для FactRecall
- у null_query `gold_doc_ids = []`, ответ `Insufficient information.`
- выборки генерации и demo выбираются по seed и длине вопроса до любых результатов поиска и ответов. Demo берёт первый вопрос каждого типа (comparison, temporal, null, inference) в порядке выборки, длиной не более 240 символов

Повторный `prepare` с теми же входами даёт те же файлы. Другой seed в тот же каталог записать нельзя

## 2. Dev: выбор конфигураций

```powershell
foreach ($run in @(
    @('v-2000', '--method', 'vector'),
    @('g-2000', '--method', 'graph'),
    @('g-raw-2000', '--method', 'graph', '--graph-variant', 'raw'),
    @('bm25-2000', '--method', 'bm25'),
    @('hvg-2000', '--method', 'hybrid'),
    @('h-2000', '--method', 'hybrid', '--include-bm25'),
    @('h-prune-2000', '--method', 'hybrid', '--include-bm25', '--max-seeds', '4', '--max-neighbors', '6', '--max-hops', '1')
)) {
    $id, $flags = $run
    uv run --group embeddings python -m graph_rag.retrieval.cli search --index-dir $index --retrieval-dir $retrieval --queries $evaluation/queries.dev.jsonl --split dev --config-id $id @flags
    uv run python -m graph_rag.evaluation.cli score --gold $evaluation/gold.dev.jsonl --results $retrieval/$id/dev.jsonl --output-dir $evaluation/dev/$id
}
uv run python -m graph_rag.evaluation.cli plot --evaluation-dir $evaluation/dev --output-dir docs/results/dev --split dev
```

До запуска test на dev зафиксированы три решения. Цифры dev лежат в `docs/results/dev/comparison.csv`

- hybrid = vector + graph + BM25 (`--include-bm25`). Вариант vector + graph (`hvg-2000`) оставлен на test как ablation
- pruning: `--max-seeds 4 --max-neighbors 6 --max-hops 1`, как в пилоте retrieval
- порог отказа выбран по правилу: наибольший порог на сетке 0.01, при котором ложные отказы на ответимых dev-вопросах не превышают 5%. Для hybrid это 0.64. `confidence` не зависит от порога, поэтому сетка считается по `metrics.jsonl` из `dev/h-2000` без повторного поиска

## 3. Полный test

Параметры заморожены. Все конфигурации считаются на одном `queries.test.jsonl` и одном индексе. `score` проверяет это по хешам в manifests

| config_id | Флаги `retrieval.cli search` |
|---|---|
| v-1000 / v-2000 / v-4000 | `--method vector --context-budget N` |
| g-1000 / g-2000 / g-4000 | `--method graph --context-budget N` |
| g-raw-2000 | `--method graph --graph-variant raw` |
| h-1000 / h-2000 / h-4000 | `--method hybrid --include-bm25 --context-budget N` |
| hvg-2000 | `--method hybrid` |
| bm25-2000 | `--method bm25` |
| h-prune-2000 | `--method hybrid --include-bm25 --max-seeds 4 --max-neighbors 6 --max-hops 1` |
| h-abstain-2000 | `--method hybrid --include-bm25 --abstain-threshold 0.64` |

```powershell
uv run --group embeddings python -m graph_rag.retrieval.cli search --index-dir $index --retrieval-dir $retrieval --queries $evaluation/queries.test.jsonl --split test --config-id h-2000 --method hybrid --include-bm25
uv run python -m graph_rag.evaluation.cli score --gold $evaluation/gold.test.jsonl --results $retrieval/h-2000/test.jsonl --output-dir $evaluation/h-2000
```

Остальные строки таблицы запускаются так же. `score` отклоняет весь файл и перечисляет все нарушения сразу, если:

- в результатах смешаны конфигурации;
- повторяется `query_id`;
- не хватает строк или есть лишние;
- встречаются неизвестные или повторные `doc_id`;
- есть контекст при `abstain=true`;
- превышен бюджет или top-k;
- вопросы взяты из другого split;
- результаты построены на другом индексе

Выход `score` в `data/evaluation/<config_id>/`:

| Файл | Содержимое |
|---|---|
| `metrics.jsonl` | Метрики каждого вопроса: Recall/Hit/MRR/AllEvidence@1,3,5,10, ContextRecall, FactRecall, abstain, confidence, токены контекста, latency |
| `aggregate.json`, `aggregate.csv` | Macro-средние: общие (`all`) и отдельно по каждому типу |
| `manifest.json` | Хеши gold/results/split/документов/индекса, manifest поиска, seed, commit оценки, предупреждения |
| `generation_metrics.jsonl` | Только после `generate`: ответ, совпадение с эталоном, usage по вопросам |

Метрики:

- Recall@k / Hit@k / MRR@k / AllEvidence@k считаются по `hits`. ContextRecall считается по уникальным `context.doc_id` после упаковки и отказа
- FactRecall — доля эталонных evidence-предложений, хотя бы одно вхождение которых целиком покрыто отрывками контекста (по `start/end`, смежные отрывки объединяются). Упаковщик при любом бюджете берёт до 5 статей, поэтому ContextRecall почти не зависит от бюджета. FactRecall показывает, попал ли сам факт в отрывок
- для null_query Recall не определён. Для этого типа считается только доля отказов `null_abstain_rate`. Для ответимых вопросов считается доля ложных отказов `false_abstain_rate`
- токены контекста и latency усредняются по всем вопросам, включая отказы с нулевым контекстом. Токены — условная оценка `ceil(utf8_bytes/4)` из retrieval, а не tokenizer bonsai

## 4. Генерация и фактический расход API

Нужен личный `LLM_API_KEY` в `.env` основного checkout (формат — `.env.example`). Ключ не логируется и не попадает в manifests. Клиент работает последовательно, держит запас 16 RPM / 80k TPM и выполняет до 4 попыток. При 429 он ждёт по `Retry-After`, при сетевых ошибках и 5xx — по экспоненциальной задержке. Параметры запроса: `temperature=0`, `max_tokens=256`, `chat_template_kwargs.enable_thinking=false`. Prompt: [generation.py](../src/graph_rag/evaluation/generation.py), версия `answer-v1`. В prompt входят только вопрос и `context_text` с doc_id

Сначала план и пилот, затем вся подвыборка:

```powershell
$env_file = '.env'
foreach ($id in @('v-2000', 'g-2000', 'h-2000', 'h-abstain-2000')) {
    uv run python -m graph_rag.evaluation.cli generate --results $retrieval/$id/test.jsonl --queries $evaluation/queries.test.jsonl --sample $evaluation/generation_sample.json --output $evaluation/$id/generation.jsonl --env-file $env_file --dry-run
}
uv run python -m graph_rag.evaluation.cli generate --results $retrieval/h-2000/test.jsonl --queries $evaluation/queries.test.jsonl --sample $evaluation/generation_sample.json --output $evaluation/h-2000/generation.jsonl --env-file $env_file --limit 4
foreach ($id in @('v-2000', 'g-2000', 'h-2000', 'h-abstain-2000')) {
    uv run python -m graph_rag.evaluation.cli generate --results $retrieval/$id/test.jsonl --queries $evaluation/queries.test.jsonl --sample $evaluation/generation_sample.json --output $evaluation/$id/generation.jsonl --env-file $env_file
    uv run python -m graph_rag.evaluation.cli score --gold $evaluation/gold.test.jsonl --results $retrieval/$id/test.jsonl --output-dir $evaluation/$id
}
```

После пилота проверьте в `generation.jsonl`:

- `llm_*_tokens` заполнены из usage API;
- `reasoning_detected=false`;
- `finish_reason=stop`

Если шлюз отклонит `chat_template_kwargs`, измените `DISABLE_REASONING` и `PROMPT_VERSION`. Это даст новый cache key, и старые ответы повторно не используются

`generate` дописывает записи построчно. Повторный запуск берёт уже измеренные ответы с тем же cache key: модель, URL, prompt, контекст, параметры и config_id. Повторно отправляются только ответы с ошибкой. Если поиск отказал до генерации, запись получает 0 запросов и 0 токенов. В записи сохраняются:

- usage каждой попытки;
- попытки без usage (`usage_unknown_calls`);
- ошибка, latency и ожидание лимита

Средние в отчёте считаются только по полным парам: вопросам с ответом и usage. Их число показывается рядом с точкой на графике. `answer_exact` — нормализованное точное совпадение, `answer_contains` — вхождение эталона целыми словами. Это вспомогательные метрики; главная метрика оценки — retrieval

Оценка без ключа: 4 метода × 64 вопроса — не больше 256 запросов. При 16 RPM это минимум 16 минут. Точное число запросов, ранние отказы и оценку токенов показывает `--dry-run`

## 5. Таблицы, Парето и расход

[Локальный HTML-отчёт](results/report.html) открывается напрямую в браузере. Он содержит данные текущего эксперимента; после пересчёта результатов встроенные данные отчёта нужно обновить

### Сравнение компактного контекста

Дополнительный эксперимент сравнивает семь поисковиков при одинаковом бюджете 2000 токенов: vector, BM25, graph, vector + BM25, graph + BM25, graph + vector и полный гибрид. Для каждого графового метода добавлена парная конфигурация с триплетами. Ранжировка, top-10 и максимум пять статей остаются одинаковыми

Метод graph использует BM25 как сигнал релевантности при обходе графа. В graph + BM25 независимая выдача BM25 дополнительно объединяется с графовой через RRF. Vector + BM25 объединяет векторную и лексическую выдачи тем же способом

В компактном варианте передаются заголовок, дата публикации, ссылка на статью и до трёх триплетов на документ с максимальным пересечением терминов запроса. Включаются квалификаторы и идентификаторы источников. Ограничение триплетов зафиксировано до прогона; полный текст пассажей в этот контекст не входит

`ContextRecall` оценивает покрытие эталонных статей, из которых представлены триплеты. `FactRecall` по точным текстовым смещениям для этого формата не определён. Совпадающие Recall@5 и ContextRecall сами по себе не доказывают одинаковое качество ответов. Для этого нужны ответ модели и фактический usage на одинаковой подвыборке

Полный повтор всех 20 конфигураций на фиксированных dev и test:

```powershell
uv sync --locked --group embeddings
uv run --group embeddings python -m graph_rag.retrieval.cli build --index-dir data/index --retrieval-dir data/retrieval
uv run --group embeddings python scripts/run_comparison.py --split dev
uv run --group embeddings python scripts/run_comparison.py --split test
uv run python -m graph_rag.evaluation.cli plot --evaluation-dir data/evaluation/dev --output-dir docs/results/dev --split dev
uv run python -m graph_rag.evaluation.cli plot --evaluation-dir data/evaluation --output-dir docs/results
```

Скрипт использует общие для каждого вопроса кеши векторных оценок, BM25 и обхода графа. Метрики качества и объём контекста сопоставимы; измеренное время поиска с кешами не является сравнительным benchmark отдельных поисковиков

Для измерения фактического расхода на общей сбалансированной подвыборке используйте один общий клиент со своим ключом в `.env`. Первые 16 вопросов (по четыре каждого типа) дают сравнение всех 11 основных конфигураций; `--limit 64` расширяет прогон до полной выборки без повторных вызовов для уже измеренных вопросов

```powershell
uv run python scripts/run_generation_comparison.py --limit 16
uv run python -m graph_rag.evaluation.cli plot --evaluation-dir data/evaluation --output-dir docs/results
```

Сравниваем только ответы с измеренным usage. Проверяем число полных пар в каждой конфигурации; при ошибках API повторяем недостающие запросы перед итоговым сравнением

```powershell
uv run python -m graph_rag.evaluation.cli plot --evaluation-dir $evaluation --output-dir docs/results
```

| Файл | Содержимое |
|---|---|
| `comparison.csv`, `comparison.json` | Для каждой конфигурации: Recall@5, MRR@10, Hit@5, AllEvidence@5, Recall@10, ContextRecall, FactRecall, null abstain, false abstain, средние и p95 токенов контекста и latency, n. Колонки `gen_*` — подвыборка с фактическим usage |
| `comparison_by_type.csv` | Те же метрики по типам вопросов |
| `usage.json` | Раздельно: исторический расход разметки, локальный импорт команды, retrieval без LLM, все попытки генерации по журналам |
| `pareto_context.png/svg` | Полный test: средние оценочные токены контекста → ContextRecall |
| `pareto_facts.png/svg` | Полный test: те же токены → FactRecall. Здесь виден эффект бюджета |
| `pareto_api.png/svg` | Подвыборка генерации: средние фактические `total_tokens` API → ContextRecall на тех же query_id. Появляется после `generate` |
| `pareto_answers.png/svg` | Та же подвыборка: фактические `total_tokens` API → доля точных ответов |

Точка лежит на фронте, если никакая другая конфигурация не дешевле при не худшем качестве (или не лучше при не большей стоимости). Совпадающие точки обе остаются на фронте

Исторический расход разметки: 8 009 078 токенов по успешным записям (3 647 349 входных и 4 361 729 выходных). Сумма всех 2434 записей с повторами — 8 040 767; какая её часть тарифицирована, неизвестно. Импорт командой выполнялся локально и LLM не вызывал. Это не делает историческую разметку бесплатной

## 6. Порядок защиты

1. Граф: статистика, сущности, связи, хранение и токены индексации

   ```powershell
   uv run python -m graph_rag.indexing.cli inspect --index-dir $index --entity 'Sam Bankman-Fried' --limit 12
   ```

   Происхождение разметки, очистка и исторический расход: [indexing.md](indexing.md) и `docs/results/usage.json`

2. Живой прогон: для каждого вопроса заново выполняются поиск и вызов bonsai2-27b. Вывод: вопрос, статьи с URL, отметки gold, графовые пути с направлением фактов, ответ, источники и usage. По умолчанию используется `h-abstain-2000`. На null_query поиск отказывает до вызова API: 0 запросов, 0 токенов

   ```powershell
   uv run --group embeddings python -m graph_rag.evaluation.cli demo --index-dir $index --retrieval-dir $retrieval --queries $evaluation/queries.test.jsonl --sample $evaluation/demo_sample.json --gold $evaluation/gold.test.jsonl --env-file .env --log $evaluation/demo/generation.jsonl
   ```

   Если шлюз недоступен, добавьте `--offline`. Поиск останется живым, а вывод начнётся с `OFFLINE MODE` и не покажет ответ модели. Чтобы сравнить методы на тех же вопросах, передайте несколько `--config-id`, например `--config-id v-2000 --config-id g-2000 --config-id h-2000`

3. Сравнение: `docs/results/comparison.csv`, `comparison_by_type.csv` и графики Парето. Показать vector / graph / hybrid при бюджете 2000, влияние бюджета (1000 / 4000), pruning, ранний отказ и raw / dedup

## Проверки

```powershell
uv run --group embeddings ruff check .
uv run --group embeddings ruff format --check .
uv run --group embeddings ty check
uv run --group embeddings pytest
```

Unit-тесты не обращаются к сети и не загружают модель. Что проверяется:

- метрики на вручную посчитанных примерах, в том числе gold={A,B}, hits=[C,A,D] → @3 Recall 0.5, Hit 1, MRR 0.5, AllEvidence 0;
- покрытие факта смежными и разорванными отрывками;
- null_query и несопоставленный gold;
- повторы `doc_id`, неполный файл результатов и результаты другого split;
- стабильность split и группировка дублей;
- доминирование и совпадающие точки Парето;
- 429 с `Retry-After`, таймауты, 4xx без повтора, отсутствие usage и маскирование ключа;
- resume генерации;
- построение таблиц и графиков
