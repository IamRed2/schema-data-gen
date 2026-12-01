"""Evaluate facts in held-out public-data summaries with local EXAONE Q4."""

import argparse
import json
import random
import re
import sys
from datetime import date
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from schema_generator.llama_server_backend import load_server_backend
from training.operational_data import NYC_SOURCE, USGS_SOURCE


def fact_checks(context, answer):
    if "observation" in context:
        observation = context["observation"]
        magnitude = re.escape(f"{observation['magnitude']:g}")
        day = date.fromisoformat(observation["occurred_at"][:10])
        dates = (day.isoformat(), f"{day.year}년 {day.month}월 {day.day}일",
                 f"{day:%B} {day.day}, {day.year}", f"{day.day} {day:%B} {day.year}")
        return {
            "place": observation["place"].casefold() in answer.casefold(),
            "utc_date": any(value.casefold() in answer.casefold() for value in dates),
            "magnitude": bool(re.search(r"(?:규모\s*|\bmagnitude\s+(?:of\s+)?|\bM\s*)" +
                                        magnitude + r"(?:\.0+)?(?!\d|\.\d)", answer, re.IGNORECASE)),
        }
    return {
        **{key: context[key].casefold() in answer.casefold() for key in ("agency", "problem", "detail", "status")},
        "count": bool(re.search(r"(?<![\d,])" + str(context["request_count"]) + r"(?![\d,])", answer.replace(",", ""))),
    }


def main():
    parser = argparse.ArgumentParser()
    for key in ("model", "runner", "adapter", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    dataset = [json.loads(line) for line in (ROOT / "training/test/values.jsonl").read_text(encoding="utf-8").splitlines()]
    rng = random.Random(42)
    cases = [row for source in (NYC_SOURCE, USGS_SOURCE)
             for language in ("Korean", "English")
             for row in rng.sample([r for r in dataset if r["source"] == source
                                    and r["request"]["output_language"] == language], 4)]
    results = []
    with load_server_backend(args.runner.resolve(), args.model.resolve(), args.adapter.resolve(), "gpu") as run:
        for row in cases:
            request = row["request"]
            result = {"id": row["id"], "source": row["source"], "language": request["output_language"],
                      "input": request["context"], "description": request["field_schema"]["description"],
                      "target": row["target"]}
            start = perf_counter()
            try:
                result["actual"] = run(request, 42)
                result["checks"] = fact_checks(result["input"], result["actual"])
            except (ValueError, RuntimeError) as error:
                result["error"] = str(error)
            result["seconds"] = round(perf_counter() - start, 3)
            results.append(result)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{sum(bool(r.get('checks')) and all(r['checks'].values()) for r in results)}/{len(results)} strict fact matches")


if __name__ == "__main__":
    main()
