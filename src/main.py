"""Проверка одного отзыва."""

import asyncio
import json
import sys

from data import CASES
from workflows import WORKFLOWS, create_analyzer, run_to_dict

# Выберите ID отзыва из data.py.
REVIEW_ID = "R12"

# Вставьте свой отзыв или оставьте None для выбора по ID.
REVIEW_TEXT = None


# Запуск обеих архитектур.
async def main() -> int:
    if REVIEW_TEXT is None:
        case = next((case for case in CASES if case["id"] == REVIEW_ID), None)
    else:
        case = {"text": REVIEW_TEXT}

    if case is None:
        print(f"Отзыв с ID {REVIEW_ID} не найден.", file=sys.stderr)
        return 1

    try:
        analyzer = create_analyzer()
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1

    runs = {}
    async with analyzer.client:
        for workflow in WORKFLOWS:
            run = await analyzer.run_workflow(workflow, case["text"])
            details = run_to_dict(run)
            if "expected" in case:
                details["matches_expected"] = run.matches_expected(case["expected"])
            runs[workflow] = details

    result = {
        "provider": analyzer.provider,
        "model": analyzer.model,
        "generation_mode": analyzer.generation_mode,
        **case,
        "runs": runs,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if all(run["success"] for run in runs.values()) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
