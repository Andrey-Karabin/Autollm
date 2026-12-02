import asyncio
import json
import sys

from data import CASES
from workflows import WORKFLOWS, create_analyzer, run_to_dict

REVIEW_ID = "R07"


async def main() -> int:
    case = next((case for case in CASES if case["id"] == REVIEW_ID), None)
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
            details["matches_expected"] = details["analysis"] == case["expected"]
            runs[workflow] = details

    print(json.dumps({**case, "runs": runs}, ensure_ascii=False, indent=2))
    return 0 if all(run["success"] for run in runs.values()) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
