"""Команды оценки: prepare, score, generate, plot, demo"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

from graph_rag.evaluation.datasets import (
    DEFAULT_DEV_FRACTION,
    DEFAULT_SEED,
    GENERATION_PER_TYPE,
    prepare_evaluation,
)
from graph_rag.evaluation.experiment import score_run
from graph_rag.evaluation.generation import run_generation
from graph_rag.evaluation.llm import load_settings
from graph_rag.evaluation.plots import build_report


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Оценка поиска и генерации MultiHopRAG")
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="split, query-only входы, gold и выборки")
    prepare.add_argument("--questions", type=Path, required=True)
    prepare.add_argument("--documents", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument("--seed", type=int, default=DEFAULT_SEED)
    prepare.add_argument("--dev-fraction", type=float, default=DEFAULT_DEV_FRACTION)
    prepare.add_argument("--generation-per-type", type=int, default=GENERATION_PER_TYPE)

    score = commands.add_parser("score", help="метрики одного batch поиска (и генерации)")
    score.add_argument("--gold", type=Path, required=True)
    score.add_argument("--results", type=Path, required=True)
    score.add_argument("--output-dir", type=Path, required=True)
    score.add_argument("--documents", type=Path)
    score.add_argument("--generation", type=Path)

    generate = commands.add_parser("generate", help="ответы модели на фиксированной выборке")
    generate.add_argument("--results", type=Path, required=True)
    generate.add_argument("--queries", type=Path, required=True)
    generate.add_argument("--sample", type=Path, required=True)
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--env-file", type=Path)
    generate.add_argument("--limit", type=int, help="первые N вопросов выборки (пилот)")
    generate.add_argument("--dry-run", action="store_true", help="только план и оценка расхода")

    plot = commands.add_parser("plot", help="таблицы и Парето-графики для docs/results")
    plot.add_argument("--evaluation-dir", type=Path, required=True)
    plot.add_argument("--output-dir", type=Path, required=True)
    plot.add_argument("--split", choices=["dev", "test"], default="test")

    demo = commands.add_parser("demo", help="живой поиск и ответ для демонстрации")
    demo.add_argument("--index-dir", type=Path, required=True)
    demo.add_argument("--retrieval-dir", type=Path, required=True)
    demo.add_argument("--queries", type=Path, required=True)
    demo.add_argument("--sample", type=Path, required=True)
    demo.add_argument("--config-id", action="append", dest="config_ids")
    demo.add_argument("--env-file", type=Path)
    demo.add_argument("--gold", type=Path, help="показать эталон после ответа")
    demo.add_argument("--log", type=Path, help="дописать записи ответов для учёта расхода")
    demo.add_argument("--offline", action="store_true", help="не вызывать модель")
    return parser


def main() -> None:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = make_parser()
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            manifest = prepare_evaluation(
                args.questions,
                args.documents,
                args.output_dir,
                seed=args.seed,
                dev_fraction=args.dev_fraction,
                generation_per_type=args.generation_per_type,
            )
            split = manifest["split"]
            counts = split.get("counts") if isinstance(split, dict) else None
            print(json.dumps({"output_dir": str(args.output_dir), "counts": counts}, indent=2))
        elif args.command == "score":
            summary = score_run(
                args.gold,
                args.results,
                args.output_dir,
                documents_path=args.documents,
                generation_path=args.generation,
            )
            rows = summary["retrieval"]
            overall = rows[0] if isinstance(rows, list) and rows else {}
            print(json.dumps({"config_id": summary["config_id"], "all": overall}, indent=2))
        elif args.command == "generate":
            result = run_generation(
                args.results,
                args.queries,
                args.sample,
                args.output,
                load_settings(args.env_file),
                limit=args.limit,
                dry_run=args.dry_run,
            )
            print(json.dumps(result, indent=2))
        elif args.command == "plot":
            for path in build_report(args.evaluation_dir, args.output_dir, split=args.split):
                print(path)
        elif args.command == "demo":
            from graph_rag.evaluation.demo import run_demo

            run_demo(
                args.index_dir,
                args.retrieval_dir,
                args.queries,
                args.sample,
                args.config_ids or ["h-abstain-2000"],
                env_file=args.env_file,
                offline=args.offline,
                gold_path=args.gold,
                log_path=args.log,
            )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
