"""Бенчмарк One-shot и Parallel."""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

import pandas as pd

from data import CASES
from workflows import WORKFLOWS, ReviewAnalyzer, RunResult, create_analyzer, run_to_dict

# Путь для сохранения отчёта.
REPORT_PATH = Path("results.json")
SCORED_FIELDS = ("category", "reason", "sentiment", "urgency")


# Метрики одной архитектуры.
def summarize(results: list[tuple[dict, RunResult]]) -> dict:
    token_counts = [run.total_tokens for _, run in results if run.total_tokens is not None]
    return {
        "cases": len(results),
        "success_rate": mean(run.success for _, run in results),
        **{
            f"{field}_accuracy": mean(
                run.analysis is not None and getattr(run.analysis, field) == case["expected"][field]
                for case, run in results
            )
            for field in SCORED_FIELDS
        },
        "exact_match_rate": mean(
            run.analysis is not None and run.analysis.model_dump() == case["expected"]
            for case, run in results
        ),
        "mean_wall_s": mean(run.wall_time_s for _, run in results),
        "mean_calls": mean(run.api_calls for _, run in results),
        "mean_tokens": mean(token_counts) if token_counts else None,
        "runs_with_known_tokens": len(token_counts),
    }


# Полный прогон и запись отчёта.
async def run_benchmark(analyzer: ReviewAnalyzer, output: Path) -> int:
    started = datetime.now(UTC)
    results = {method: [] for method in WORKFLOWS}
    rows = []
    for case in CASES:
        case_runs = {}
        for method in WORKFLOWS:
            run = await analyzer.run_workflow(method, case["text"])
            results[method].append((case, run))
            case_runs[method] = run_to_dict(run)
            status = "OK" if run.success else run.error
            print(f"{case['id']} {method}: {status} ({run.wall_time_s:.2f} с)", file=sys.stderr, flush=True)
        rows.append({**case, "runs": case_runs})

    summary = {method: summarize(runs) for method, runs in results.items()}
    report = {
        "model": analyzer.model,
        "json_mode": analyzer.use_json_mode,
        "started_at": started.isoformat(),
        "summary": summary,
        "cases": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    report_file = NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False)
    temporary_path = Path(report_file.name)
    try:
        with report_file:
            json.dump(report, report_file, ensure_ascii=False, indent=2)
            report_file.write("\n")
        temporary_path.replace(output)
    finally:
        temporary_path.unlink(missing_ok=True)

    print(pd.DataFrame(summary).round(3).to_string(na_rep="н/д"))
    print(f"\nРезультаты сохранены в {output}")
    return 0 if all(metrics["success_rate"] > 0 for metrics in summary.values()) else 1


async def main() -> int:
    try:
        analyzer = create_analyzer()
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1

    async with analyzer.client:
        try:
            return await run_benchmark(analyzer, REPORT_PATH)
        except OSError as exc:
            print(f"Ошибка записи отчёта: {exc}", file=sys.stderr)
            return 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
