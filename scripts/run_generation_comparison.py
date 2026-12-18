"""Измеряет расход API на одинаковой сбалансированной выборке для всех методов"""

import argparse
import json
import time
from pathlib import Path

from graph_rag.evaluation.experiment import score_run
from graph_rag.evaluation.generation import run_generation
from graph_rag.evaluation.llm import LLMClient, load_settings

CONFIG_IDS = (
    "g-2000",
    "g-triplets",
    "g-bm25-2000",
    "g-bm25-triplets",
    "bm25-2000",
    "v-2000",
    "v-bm25-2000",
    "hvg-2000",
    "hvg-triplets",
    "h-2000",
    "h-triplets",
)


def balanced_sample(evaluation: Path) -> Path:
    sample = json.loads((evaluation / "generation_sample.json").read_text(encoding="utf-8"))
    count = sample["per_type"]
    ids = sample["query_ids"]
    groups = [ids[start : start + count] for start in range(0, len(ids), count)]
    sample["query_ids"] = [query_id for group in zip(*groups, strict=True) for query_id in group]
    sample["selection"] += "; interleaved by type for balanced prefixes"

    path = evaluation / "generation_sample.balanced.json"
    content = json.dumps(sample, ensure_ascii=False, indent=2) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") != content:
        raise ValueError("Balanced generation sample changed")

    path.write_text(content, encoding="utf-8")
    return path


def run(limit: int) -> None:
    if limit < 4 or limit > 64 or limit % 4:
        raise ValueError("Limit must be a multiple of four between 4 and 64")

    evaluation = Path("data/evaluation")
    retrieval = Path("data/retrieval")
    sample = balanced_sample(evaluation)
    settings = load_settings(Path(".env"))
    if not settings.api_key.get_secret_value():
        raise ValueError("LLM_API_KEY is missing")

    client = LLMClient.from_settings(settings)
    pending = list(CONFIG_IDS)
    while pending:
        ready = [
            config_id
            for config_id in pending
            if (retrieval / config_id / "test.jsonl").is_file()
            and (evaluation / config_id / "aggregate.json").is_file()
        ]
        if not ready:
            time.sleep(5)
            continue

        for config_id in ready:
            results = retrieval / config_id / "test.jsonl"
            output_dir = evaluation / config_id
            generation = output_dir / "generation.jsonl"
            print(f"Generation: {config_id}, {limit} questions", flush=True)
            summary = run_generation(
                results,
                evaluation / "queries.test.jsonl",
                sample,
                generation,
                settings,
                client_factory=lambda: client,
                limit=limit,
            )
            score_run(
                evaluation / "gold.test.jsonl", results, output_dir, generation_path=generation
            )
            print(json.dumps(summary, ensure_ascii=False), flush=True)
            if summary.get("written") and summary.get("written") == summary.get("errors"):
                raise RuntimeError(
                    f"All generation requests failed for {config_id}; check API access"
                )

            pending.remove(config_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Фактический расход Bonsai на общей выборке")
    parser.add_argument("--limit", type=int, default=16)
    args = parser.parse_args()
    run(args.limit)
