"""Сравнение Prompt-only, JSON mode и JSON Schema на одних и тех же отзывах."""

import asyncio
import sys
from datetime import UTC, datetime
from pathlib import Path

from benchmark import SCORED_FIELDS, save_report, summarize
from config import GENERATION_MODES, PROJECT_ROOT
from data import CASES
from workflows import WORKFLOWS, ReviewAnalyzer, RunResult, create_analyzer, run_to_dict

# Архитектура для сравнения режимов генерации: one_shot / parallel
BENCHMARK_WORKFLOW = "parallel"


def summarize_mode(results: list[tuple[dict, RunResult]]) -> dict:
    # Валидность считаем по ответам всех веток, а успешность обработки — по отзывам.
    responses = [step for _, run in results for step in run.trace if step.json_valid is not None]
    count = len(responses)
    json_ok = sum(step.json_valid is True for step in responses)
    pydantic_ok = sum(step.pydantic_valid is True for step in responses)
    return {
        "responses": count,
        "api_errors": sum(step.json_valid is None for _, run in results for step in run.trace),
        "json_valid_count": json_ok,
        "json_valid_rate": json_ok / count if count else None,
        "pydantic_valid_count": pydantic_ok,
        "pydantic_valid_rate": pydantic_ok / count if count else None,
        **summarize(results),
    }


def format_mode(metrics: dict) -> dict:
    """Компактное представление для терминала. В JSON остаются исходные числа."""
    responses = metrics["responses"]
    row = {
        "api_errors": metrics["api_errors"],
        "json_valid": f"{metrics['json_valid_count']}/{responses}" if responses else "н/д",
        "pydantic_valid": f"{metrics['pydantic_valid_count']}/{responses}" if responses else "н/д",
        "successful_cases": f"{metrics['successful_cases']}/{metrics['total_cases']}",
    }
    keys = [f"{field}_accuracy" for field in SCORED_FIELDS]
    keys.extend(["full_exact_match_rate", "mean_elapsed_time_s", "mean_tokens_per_case"])
    for key in keys:
        value = metrics[key]
        row[key] = f"{value:.3f}" if value is not None else "н/д"
    return row


async def run_benchmark_modes(analyzer: ReviewAnalyzer, output: Path) -> int:
    analyzers = {
        mode: ReviewAnalyzer(
            analyzer.client, analyzer.model, provider=analyzer.provider, generation_mode=mode,
            temperature=analyzer.temperature, max_tokens=analyzer.max_tokens,
        )
        for mode in GENERATION_MODES
    }
    if analyzer.provider == "ollama":
        print("Прогрев локальной модели вне замеров", file=sys.stderr, flush=True)
        warmup = await analyzers["prompt"].run_workflow(BENCHMARK_WORKFLOW, "Спасибо за быструю доставку!")
        if any(step.json_valid is None for step in warmup.trace):
            print(warmup.error, file=sys.stderr)
            return 1

    started = datetime.now(UTC)
    results = {mode: [] for mode in GENERATION_MODES}
    rows = []
    for index, case in enumerate(CASES):
        # Чередуем порядок, чтобы каждый режим одинаково часто был первым на новом отзыве.
        shift = index % len(GENERATION_MODES)
        runs = {}
        for mode in GENERATION_MODES[shift:] + GENERATION_MODES[:shift]:
            run = await analyzers[mode].run_workflow(BENCHMARK_WORKFLOW, case["text"])
            results[mode].append((case, run))
            runs[mode] = run_to_dict(run)
            status = "OK" if run.success else run.error
            print(f"{case['id']} {mode}: {status} ({run.elapsed_time_s:.2f} с)", file=sys.stderr, flush=True)
        rows.append({**case, "runs": runs})

    summary = {mode: summarize_mode(runs) for mode, runs in results.items()}
    report = {
        "provider": analyzer.provider,
        "model": analyzer.model,
        "workflow": BENCHMARK_WORKFLOW,
        "generation_modes": GENERATION_MODES,
        "temperature": analyzer.temperature,
        "max_tokens": analyzer.max_tokens,
        "started_at": started.isoformat(),
        "summary": summary,
        "cases": rows,
    }
    table = {mode: format_mode(metrics) for mode, metrics in summary.items()}
    save_report(report, output, display_summary=table)
    expected_responses = len(CASES) * (3 if BENCHMARK_WORKFLOW == "parallel" else 1)
    return 0 if all(metrics["responses"] == expected_responses for metrics in summary.values()) else 1


async def main() -> int:
    if BENCHMARK_WORKFLOW not in WORKFLOWS:
        print(f"Допустимые значения BENCHMARK_WORKFLOW: {', '.join(WORKFLOWS)}", file=sys.stderr)
        return 1

    try:
        analyzer = create_analyzer()
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1

    output = PROJECT_ROOT / "results" / analyzer.provider / f"results_modes_{BENCHMARK_WORKFLOW}.json"
    print(f"Провайдер {analyzer.provider}, модель {analyzer.model}, архитектура {BENCHMARK_WORKFLOW}", file=sys.stderr)
    async with analyzer.client:
        try:
            return await run_benchmark_modes(analyzer, output)
        except OSError as exc:
            print(f"Ошибка записи отчёта: {exc}", file=sys.stderr)
            return 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
