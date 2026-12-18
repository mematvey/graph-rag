"""Сравнительные таблицы, учёт расхода и Парето-графики по реальным агрегатам"""

from __future__ import annotations

import io
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from matplotlib import rc_context
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox

from graph_rag.evaluation.contracts import load_generation_log
from graph_rag.evaluation.datasets import ANSWERABLE_TYPES, NULL_TYPE, SPLIT_MANIFEST
from graph_rag.evaluation.experiment import csv_text
from graph_rag.evaluation.files import read_json, write_json, write_text_atomic
from graph_rag.evaluation.metrics import ExperimentPoint, pareto_frontier

Row = dict[str, object]

# Категориальные слоты 1–3 эталонной палитры проходят all-pairs проверку для scatter;
# справочные методы вне трёх основных идут нейтральным серым с отдельным маркером
METHOD_STYLE: dict[str, tuple[str, str]] = {
    "vector": ("#355f80", "o"),
    "graph": ("#a75b42", "s"),
    "hybrid": ("#57785a", "D"),
}
OTHER_STYLE = ("#8a8a8a", "^")
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
SURFACE = "#faf9f5"
METHOD_ORDER = {"vector": 0, "graph": 1, "hybrid": 2, "bm25": 3}

CONFIG_FIELDS = (
    "context_budget",
    "context_mode",
    "graph_variant",
    "include_bm25",
    "max_seeds",
    "max_hops",
    "max_neighbors",
    "abstain_threshold",
)
RETRIEVAL_FIELDS = (
    "n_questions",
    "n_answerable",
    "n_null",
    "recall_at_5",
    "mrr_at_10",
    "hit_at_5",
    "all_evidence_at_5",
    "recall_at_10",
    "context_recall",
    "fact_recall",
    "null_abstain_rate",
    "false_abstain_rate",
    "context_tokens_mean",
    "context_tokens_p95",
    "latency_ms_mean",
    "latency_ms_p95",
)
GENERATION_FIELDS = (
    "n_queries",
    "n_complete_pairs",
    "n_errors",
    "api_total_tokens_mean",
    "api_total_tokens_p95",
    "api_calls_mean",
    "context_recall",
    "fact_recall",
    "recall_at_5",
    "answer_exact_rate",
    "answer_contains_rate",
    "null_abstain_rate",
    "false_abstain_rate",
    "llm_latency_ms_mean",
)
TYPE_FIELDS = (
    "n_questions",
    "recall_at_5",
    "mrr_at_10",
    "hit_at_5",
    "all_evidence_at_5",
    "context_recall",
    "fact_recall",
    "null_abstain_rate",
    "false_abstain_rate",
    "context_tokens_mean",
)


@dataclass(frozen=True, slots=True)
class RunSummary:
    config_id: str
    method: str
    split: str
    retrieval_config: Row
    retrieval: dict[str, Row]
    generation: dict[str, Row]
    spend: Row | None

    @property
    def budget(self) -> int:
        value = self.retrieval_config.get("context_budget")
        return value if isinstance(value, int) else 0


def _mapping(value: object) -> Row:
    return {str(k): v for k, v in value.items()} if isinstance(value, dict) else {}


def _rows_by_group(value: object) -> dict[str, Row]:
    rows = value if isinstance(value, list) else []
    return {str(row.get("group")): row for row in map(_mapping, rows) if row.get("group")}


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def load_summaries(evaluation_dir: Path, split: str = "test") -> list[RunSummary]:
    """Агрегаты score из <evaluation_dir>/<config_id>/aggregate.json нужного split"""
    summaries: list[RunSummary] = []
    for path in sorted(evaluation_dir.glob("*/aggregate.json")):
        data = _mapping(read_json(path))
        if data.get("split") != split:
            continue
        generation = _mapping(data.get("generation"))
        summaries.append(
            RunSummary(
                config_id=str(data.get("config_id")),
                method=str(data.get("method")),
                split=split,
                retrieval_config=_mapping(data.get("retrieval_config")),
                retrieval=_rows_by_group(data.get("retrieval")),
                generation=_rows_by_group(generation.get("groups")),
                spend=_mapping(generation.get("spend_all_attempts")) or None,
            )
        )
    if not summaries:
        raise ValueError(f"No {split} aggregates under {evaluation_dir}")
    return sorted(summaries, key=lambda s: (METHOD_ORDER.get(s.method, 9), s.budget, s.config_id))


def comparison_rows(summaries: Sequence[RunSummary]) -> list[Row]:
    rows: list[Row] = []
    for summary in summaries:
        row: Row = {"config_id": summary.config_id, "method": summary.method}
        row.update({name: summary.retrieval_config.get(name) for name in CONFIG_FIELDS})
        overall = summary.retrieval.get("all", {})
        row.update({name: overall.get(name) for name in RETRIEVAL_FIELDS})
        generation = summary.generation.get("all", {})
        row.update({f"gen_{name}": generation.get(name) for name in GENERATION_FIELDS})
        rows.append(row)
    return rows


def by_type_rows(summaries: Sequence[RunSummary]) -> list[Row]:
    rows: list[Row] = []
    for summary in summaries:
        for group in ("all", *ANSWERABLE_TYPES, NULL_TYPE):
            values = summary.retrieval.get(group)
            if values is None:
                continue
            row: Row = {"config_id": summary.config_id, "method": summary.method, "group": group}
            row.update({name: values.get(name) for name in TYPE_FIELDS})
            rows.append(row)
    return rows


def _generation_spend(path: Path) -> Row:
    records = load_generation_log(path)
    return {
        "records": len(records),
        "api_requests": sum(r.llm_calls for r in records),
        "usage_unknown_requests": sum(r.usage_unknown_calls for r in records),
        "prompt_tokens": sum(r.llm_prompt_tokens for r in records),
        "completion_tokens": sum(r.llm_completion_tokens for r in records),
        "total_tokens": sum(r.llm_total_tokens for r in records),
    }


def usage_summary(evaluation_dir: Path) -> Row:
    """Исторический расход разметки, импорт команды и фактические вызовы генерации раздельно"""
    candidates = [evaluation_dir / SPLIT_MANIFEST, evaluation_dir.parent / SPLIT_MANIFEST]
    found = next((path for path in candidates if path.is_file()), None)
    split_manifest = _mapping(read_json(found)) if found else {}
    documents = _mapping(split_manifest.get("documents"))
    index_manifest_path = Path(str(documents.get("path", ""))).parent / "manifest.json"
    index_manifest = (
        _mapping(read_json(index_manifest_path)) if index_manifest_path.is_file() else {}
    )
    audit = _mapping(index_manifest.get("audit"))
    logs: dict[str, Row] = {}
    for path in sorted(evaluation_dir.rglob("generation*.jsonl")):
        if path.name == "generation_metrics.jsonl":
            continue
        logs[path.relative_to(evaluation_dir).as_posix()] = _generation_spend(path)
    totals = {
        key: sum(int(_number(spend.get(key)) or 0) for spend in logs.values())
        for key in (
            "api_requests",
            "usage_unknown_requests",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
        )
    }
    return {
        "historical_markup": {
            "successful_records": audit.get("successful_usage"),
            "all_records": audit.get("all_record_usage"),
            "records": audit.get("records"),
            "failed_records": audit.get("failed_records"),
            "note": (
                "usage of the provided extraction log; the sum of all records is not a confirmed "
                "billed amount; the markup was not re-run by the team"
            ),
        },
        "team_index_import": {
            "llm_tokens": index_manifest.get("current_indexing_llm_tokens"),
            "note": "local import of the provided markup; the historical cost still applies",
        },
        "retrieval": {"llm_tokens": 0, "note": "local embeddings, BM25 and graph traversal"},
        "generation_logs": logs,
        "generation_total": totals,
    }


def _style(method: str) -> tuple[str, str]:
    return METHOD_STYLE.get(method, OTHER_STYLE)


# Смещения подписи в points: справа и слева от точки, затем дальше по вертикали
LABEL_OFFSETS: tuple[tuple[float, float, str], ...] = (
    (8, 5, "left"),
    (8, -13, "left"),
    (-8, 5, "right"),
    (-8, -13, "right"),
    (8, 16, "left"),
    (8, -24, "left"),
    (-8, 16, "right"),
    (-8, -24, "right"),
    (8, 27, "left"),
    (8, -35, "left"),
)
NEAR_PX = 6.0
MARKER_PX = 11.0


def _place_labels(
    figure: Figure,
    axes: Axes,
    points: Sequence[ExperimentPoint],
    labels: Mapping[str, str],
    on_frontier: set[str],
) -> None:
    """Прямые подписи без наложений: точки ближе NEAR_PX px получают одну общую подпись"""
    renderer = FigureCanvasAgg(figure).get_renderer()
    frame = axes.get_window_extent(renderer)
    ordered = sorted(points, key=lambda p: (p.tokens_per_query, -p.quality, p.config_id))
    pixels = {
        p.config_id: axes.transData.transform((p.tokens_per_query, p.quality)) for p in ordered
    }
    groups: list[list[ExperimentPoint]] = []
    for point in ordered:
        x, y = pixels[point.config_id]
        for group in groups:
            gx, gy = pixels[group[0].config_id]
            if abs(gx - x) <= NEAR_PX and abs(gy - y) <= NEAR_PX:
                group.append(point)
                break
        else:
            groups.append([point])
    occupied = [
        Bbox.from_extents(x - MARKER_PX, y - MARKER_PX, x + MARKER_PX, y + MARKER_PX)
        for x, y in pixels.values()
    ]
    for group in groups:
        exact = all(
            (p.tokens_per_query, p.quality) == (group[0].tokens_per_query, group[0].quality)
            for p in group
        )
        text = (" = " if exact else " / ").join(labels.get(p.config_id, p.config_id) for p in group)
        bold = any(p.config_id in on_frontier for p in group)
        anchor = (group[0].tokens_per_query, group[0].quality)
        chosen = None
        for dx, dy, align in LABEL_OFFSETS:
            annotation = axes.annotate(
                text,
                anchor,
                xytext=(dx, dy),
                textcoords="offset points",
                ha=align,
                fontsize=8,
                color=TEXT,
                fontweight="bold" if bold else "normal",
            )
            box = annotation.get_window_extent(renderer).padded(2)
            inside = frame.contains(box.x0, box.y0) and frame.contains(box.x1, box.y1)
            if inside and not any(box.overlaps(other) for other in occupied):
                chosen = box
                break
            annotation.remove()
        if chosen is None:
            dx, dy, align = LABEL_OFFSETS[0]
            annotation = axes.annotate(
                text,
                anchor,
                xytext=(dx, dy),
                textcoords="offset points",
                ha=align,
                fontsize=8,
                color=TEXT,
                fontweight="bold" if bold else "normal",
            )
            chosen = annotation.get_window_extent(renderer)
        occupied.append(chosen)


def plot_frontier(
    points: Sequence[ExperimentPoint],
    methods: Mapping[str, str],
    labels: Mapping[str, str],
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    note: str,
    stem: Path,
) -> list[Path]:
    """Scatter конфигураций, Парето-фронт ступенькой и прямые подписи каждой точки"""
    frontier = pareto_frontier(points)
    on_frontier = {point.config_id for point in frontier}
    figure = Figure(figsize=(9, 6), dpi=150, facecolor=SURFACE)
    axes = figure.subplots()
    axes.set_facecolor(SURFACE)
    xs = [p.tokens_per_query for p in frontier]
    ys = [p.quality for p in frontier]
    if frontier:
        axes.step(
            xs,
            ys,
            where="post",
            color="#9b876c",
            linewidth=1.5,
            linestyle="-",
            zorder=1,
            label="Фронт Парето",
        )
    seen: set[str] = set()
    for point in points:
        method = methods[point.config_id]
        color, marker = _style(method)
        axes.scatter(
            [point.tokens_per_query],
            [point.quality],
            s=90 if point.config_id in on_frontier else 64,
            color=color,
            marker=marker,
            edgecolors=SURFACE,
            linewidths=2,
            zorder=3,
            label=method if method not in seen else None,
        )
        seen.add(method)
    axes.set_title(title, color=TEXT, fontsize=11, loc="left", pad=28)
    axes.set_xlabel(xlabel, color=TEXT_SECONDARY, fontsize=9)
    axes.set_ylabel(ylabel, color=TEXT_SECONDARY, fontsize=9)
    axes.grid(axis="y", color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    for side in ("top", "right"):
        axes.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axes.spines[side].set_color(GRID)
    axes.tick_params(colors=TEXT_SECONDARY, labelsize=8)
    axes.margins(x=0.12, y=0.12)
    axes.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        ncol=len(seen) + 1,
        frameon=False,
        fontsize=8,
        labelcolor=TEXT,
    )
    figure.text(0.01, 0.01, note, fontsize=7, color=TEXT_SECONDARY)
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    _place_labels(figure, axes, points, labels, on_frontier)
    paths = [stem.with_suffix(".png"), stem.with_suffix(".svg")]
    stem.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(paths[0], facecolor=SURFACE, metadata={"Software": None})
    buffer = io.StringIO()
    with rc_context({"svg.hashsalt": "graph-rag-evaluation"}):
        figure.savefig(buffer, format="svg", facecolor=SURFACE, metadata={"Date": None})
    svg = "\n".join(line.rstrip() for line in buffer.getvalue().splitlines()) + "\n"
    write_text_atomic(paths[1], svg)
    return paths


def context_points(
    summaries: Sequence[RunSummary], quality: str = "context_recall"
) -> list[ExperimentPoint]:
    points: list[ExperimentPoint] = []
    for summary in summaries:
        overall = summary.retrieval.get("all", {})
        x = _number(overall.get("context_tokens_mean"))
        y = _number(overall.get(quality))
        if x is not None and y is not None:
            points.append(ExperimentPoint(summary.config_id, x, y))
    return points


def api_points(
    summaries: Sequence[RunSummary], quality: str = "context_recall"
) -> list[ExperimentPoint]:
    points: list[ExperimentPoint] = []
    for summary in summaries:
        overall = summary.generation.get("all", {})
        x = _number(overall.get("api_total_tokens_mean"))
        y = _number(overall.get(quality))
        if x is not None and y is not None:
            points.append(ExperimentPoint(summary.config_id, x, y))
    return points


def build_report(evaluation_dir: Path, output_dir: Path, *, split: str = "test") -> list[Path]:
    """Компактные публичные результаты: таблицы CSV/JSON, расход и два Парето-графика"""
    summaries = load_summaries(evaluation_dir, split)
    methods = {summary.config_id: summary.method for summary in summaries}
    comparison = comparison_rows(summaries)
    by_type = by_type_rows(summaries)
    written = [
        output_dir / "comparison.csv",
        output_dir / "comparison.json",
        output_dir / "comparison_by_type.csv",
        output_dir / "usage.json",
    ]
    write_text_atomic(written[0], csv_text(comparison))
    write_json(written[1], {"split": split, "rows": comparison, "by_type": by_type})
    write_text_atomic(written[2], csv_text(by_type))
    write_json(written[3], usage_summary(evaluation_dir))

    overall = summaries[0].retrieval.get("all", {})
    for quality, name, ylabel, stem in (
        (
            "context_recall",
            "ContextRecall",
            "Доля эталонных статей в контексте",
            "pareto_context",
        ),
        (
            "fact_recall",
            "FactRecall",
            "Доля эталонных предложений в контексте",
            "pareto_facts",
        ),
    ):
        shown_configs = {
            "v-2000",
            "bm25-2000",
            "v-bm25-2000",
            "g-2000",
            "g-triplets",
            "h-2000",
            "h-triplets",
        }
        points = [p for p in context_points(summaries, quality) if p.config_id in shown_configs]
        if not points:
            continue
        written += plot_frontier(
            points,
            methods,
            {},
            title=(f"{name} и размер контекста: {split} ({overall.get('n_questions')} вопросов)"),
            xlabel=("Средний размер контекста, ≈ токенов на вопрос"),
            ylabel=ylabel,
            note=(
                "Жирным выделен фронт Парето среди выбранных методов. "
                "Контекст: все вопросы, покрытие: вопросы с ответом. "
                + (
                    "Для триплетов покрытие предложений не определено."
                    if quality == "fact_recall"
                    else "Покрытие статей не измеряет качество ответа."
                )
            ),
            stem=output_dir / stem,
        )
    generated = [s for s in summaries if s.generation.get("all")]
    if generated:
        sample = generated[0].generation["all"]
        labels = {
            s.config_id: (
                f"{s.config_id} ({s.generation['all'].get('n_complete_pairs')}"
                f"/{s.generation['all'].get('n_queries')})"
            )
            for s in generated
        }
        for quality, name, ylabel, stem in (
            ("context_recall", "ContextRecall", "ContextRecall (answerable)", "pareto_api"),
            (
                "answer_exact_rate",
                "Exact match",
                "Exact answer match (answerable)",
                "pareto_answers",
            ),
        ):
            points = api_points(generated, quality)
            if not points:
                continue
            written += plot_frontier(
                points,
                methods,
                labels,
                title=(
                    f"Fixed generation subset of {split}: {name} vs actual API tokens "
                    f"(n={sample.get('n_queries')})"
                ),
                xlabel=(
                    "Mean actual API total_tokens per question (bonsai2-27b usage; 0 for abstain)"
                ),
                ylabel=ylabel,
                note=(
                    "Labels show complete usage measurements / questions; the mean covers "
                    "complete measurements only."
                ),
                stem=output_dir / stem,
            )
    return written
