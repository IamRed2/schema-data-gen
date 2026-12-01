"""Compare customer and support-agent roles on the local GGUF runtime."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from schema_generator.llama_server_backend import load_server_backend
from schema_generator.speaker import validate_customer_message
from schema_generator.value_generator import GenerationValidator, generate_values
from training.train import load_examples


def evaluate(args, adapter, cases):
    result = {"paired_fields": [], "schema_runs": []}
    with load_server_backend(args.runner.resolve(), args.model.resolve(), adapter.resolve(), "gpu") as generate:
        for case in cases:
            request = case["request"]
            row = {"id": case["id"], "expected_speaker": case["expected_speaker"],
                   "field": request["field_name"], "context": request["context"],
                   "description": request["field_schema"]["description"], "expected": case["target"]}
            try:
                row["actual"] = generate(request, 42)
                if case["expected_speaker"] == "customer":
                    validate_customer_message(row["actual"], row["description"])
            except (ValueError, RuntimeError) as error:
                row["error"] = str(error)
            result["paired_fields"].append(row)
        for language in ("ko", "en"):
            schema_path = ROOT / f"training/test/schemas/support-ticket.{language}.schema.json"
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            validator = GenerationValidator(schema)
            run = {"language": language, "requested": args.count, "records": [],
                   "calls": 0, "retries": 0, "message_attempts": []}

            def backend(request, seed):
                run["calls"] += 1
                run["retries"] += int("previous_validation_error" in request)
                text = generate(request, seed)
                if request["field_name"] == "message":
                    run["message_attempts"].append({"context": request["context"], "text": text})
                return text

            started = perf_counter()
            try:
                for record in generate_values(validator, args.count, language, None, None,
                                              seed=42, backend=backend, stream=True):
                    run["records"].append(record)
            except (ValueError, RuntimeError) as error:
                run["error"] = str(error)
            run["seconds"] = round(perf_counter() - started, 3)
            result["schema_runs"].append(run)
    return result


def main():
    parser = argparse.ArgumentParser()
    for arg in ("model", "runner", "previous", "new", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--count", type=int, default=6)
    parser.add_argument("--only", choices=("previous", "new"))
    args = parser.parse_args()
    cases = [row for row in load_examples(ROOT / "training/test/values.jsonl") if "expected_speaker" in row]
    results = json.loads(args.out.read_text(encoding="utf-8")) if args.only == "new" and args.out.exists() else {}
    for label in (args.only,) if args.only else ("previous", "new"):
        model = evaluate(args, getattr(args, label), cases)
        results[label] = model
        args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(label, [(r["language"], len(r["records"]), r["retries"], r["seconds"])
                      for r in model["schema_runs"]], flush=True)


if __name__ == "__main__":
    main()
