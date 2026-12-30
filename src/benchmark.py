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

from config import PROJECT_ROOT
from data import CASES
from workflows import WORKFLOWS, ReviewAnalyzer, RunResult, create_analyzer, run_to_dict

SCORED_FIELDS = ("category", "reason", "sentiment", "urgency", "product_name", "order_id")


# Метрики одной архитектуры.
def summarize(results: list[tuple[dict, RunResult]]) -> dict:
    total_cases = len(results)
    successful_cases = sum(run.success for _, run in results)
    token_counts = [run.total_tokens for _, run in results if run.total_tokens is not None]
    return {
        "total_cases": total_cases,
        "successful_cases": successful_cases,
        "success_rate": successful_cases / total_cases,
        **{
            f"{field}_accuracy": mean(
                run.analysis is not None and getattr(run.analysis, field) == case["expected"][field]
                for case, run in results
            )
            for field in SCORED_FIELDS
        },
        "full_exact_match_rate": mean(
            run.matches_expected(case["expected"]) for case, run in results
        ),
        "mean_elapsed_time_s": mean(run.elapsed_time_s for _, run in results),
        "mean_calls": mean(run.api_calls for _, run in results),
        "mean_tokens_per_case": mean(token_counts) if len(token_counts) == total_cases else None,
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
            print(f"{case['id']} {method}: {status} ({run.elapsed_time_s:.2f} с)", file=sys.stderr, flush=True)
        rows.append({**case, "runs": case_runs})

    summary = {method: summarize(runs) for method, runs in results.items()}
    report = {
        "provider": analyzer.provider,
        "model": analyzer.model,
        "generation_mode": analyzer.generation_mode,
        "started_at": started.isoformat(),
        "summary": summary,
        "cases": rows,
    }
    save_report(report, output)
    return 0 if all(metrics["success_rate"] > 0 for metrics in summary.values()) else 1


def save_report(report: dict, output: Path, *, display_summary: dict | None = None) -> None:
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

    table = report["summary"] if display_summary is None else display_summary
    print(pd.DataFrame(table).round(3).to_string(na_rep="н/д"))
    print(f"\nРезультаты сохранены в {output}")


async def main() -> int:
    try:
        analyzer = create_analyzer()
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1

    output = PROJECT_ROOT / "results" / analyzer.provider / "results.json"
    print(f"Провайдер {analyzer.provider}, модель {analyzer.model}", file=sys.stderr)
    async with analyzer.client:
        try:
            return await run_benchmark(analyzer, output)
        except OSError as exc:
            print(f"Ошибка записи отчёта: {exc}", file=sys.stderr)
            return 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
