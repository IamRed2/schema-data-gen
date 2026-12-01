"""Compare local CLI modes on standard schemas with varied Python-generated facts."""

import argparse
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path
from time import perf_counter


ROOT = Path(__file__).resolve().parents[2]
INTEGER = {"type": "integer"}


def cases():
    for name, language, title, facts, heading, body in (
        ("duration", "ko", "원고 디지털화 일정", {
            "item": {"enum": ["회의록", "신청서", "안내문"]},
            "revised_days": dict(INTEGER, minimum=10, maximum=14),
            "check_days": dict(INTEGER, minimum=2, maximum=4),
        }, "자료명과 전체 작업 기간 안내를 나타내는 제목.",
         "자료명과 변경 후 전체 디지털화 기간만 표시하는 문장."),
        ("deadline", "en", "Portfolio review schedule", {
            "item": {"enum": ["Spring portfolio", "Art portfolio", "Design portfolio"]},
            "review_start": {"enum": ["2027-05-08", "2027-05-09", "2027-05-10"]},
            "upload_deadline": {"enum": ["2027-05-03", "2027-05-04", "2027-05-05"]},
        }, "Heading naming the portfolio and the upload cutoff.",
         "State the portfolio name and the full upload deadline date."),
    ):
        properties = dict(facts, subject={"type": "string", "minLength": 4, "maxLength": 100,
                                          "description": heading},
                          summary={"type": "string", "minLength": 8, "maxLength": 160,
                                   "description": body})
        yield name, language, {"type": "object", "title": title, "description": title,
                               "properties": properties, "required": list(properties)}


def check(name, row):
    summary = row["summary"]
    if name == "duration":
        exact = re.findall(r"(\d+)\s*일", summary) == [str(row["revised_days"])]
    else:
        def mentions(value):
            cutoff = date.fromisoformat(value)
            dates = (value, f"{cutoff:%B} {cutoff.day}, {cutoff.year}",
                     f"{cutoff.day} {cutoff:%B} {cutoff.year}")
            return any(value.lower() in summary.lower() for value in dates)

        exact = mentions(row["upload_deadline"]) and not mentions(row["review_start"])
    return {"facts_match": exact, "item_present": row["item"].casefold() in summary.casefold()}


def main():
    parser = argparse.ArgumentParser()
    for option in ("model", "adapter", "runner", "out"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--count", type=int, default=12)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for name, language, schema in cases():
        schema_path = args.out / f"{name}.schema.json"
        schema_path.write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")
        for mode in ("direct", "template"):
            target = args.out / f"{name}-{mode}.json"
            cmd = [sys.executable, str(ROOT / "generate.py"), str(schema_path.resolve()),
                   "--model", str(args.model.resolve()), "--adapter", str(args.adapter.resolve()),
                   "--server-runner", str(args.runner.resolve()), "--device", "gpu",
                   "--seed", "42", "--count", str(args.count), "--language", language,
                   "--out", str(target.resolve())]
            if mode == "template":
                cmd.append("--fact-templates")
            started = perf_counter()
            proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, encoding="utf-8", errors="replace")
            elapsed = perf_counter() - started
            rows = json.loads(target.read_text(encoding="utf-8")) if proc.returncode == 0 else []
            scores = [check(name, row) for row in rows]
            stats = {"case": name, "mode": mode, "seconds": round(elapsed, 3), "records": len(rows),
                     "records_per_second": round(len(rows) / elapsed, 3),
                     "facts_match": sum(score["facts_match"] for score in scores),
                     "facts_and_item_match": sum(all(score.values()) for score in scores),
                     "stderr": proc.stderr.strip(), "scores": scores}
            results.append(stats)
            print(json.dumps({key: value for key, value in stats.items() if key != "scores"},
                             ensure_ascii=False), flush=True)
    (args.out / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    if any(row["records"] != args.count for row in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
