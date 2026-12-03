"""Run the lightweight repository checks through the real generation CLI."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from schema_generator.value_generator import GenerationValidator
from tools.benchmark import CASES


QUICK = tuple((name, f"training/test/schemas/{name}.schema.json", name.rsplit(".", 1)[1])
              for name in ("customer-profile.ko", "event-booking.ko", "api-error.en"))
REPLY = next(schema for name, schema, _, _ in CASES if name == "support-reply")
MODEL = (
    ("support-ticket.ko", "training/test/schemas/support-ticket.ko.schema.json", "ko"),
    ("support-ticket.en", "training/test/schemas/support-ticket.en.schema.json", "en"),
    ("support-reply.en", REPLY, "en"),
)
SHARED = ("product-listing.en", "training/test/schemas/product-listing.en.schema.json", "en")
RELEASE = (QUICK[0], MODEL[0], SHARED, MODEL[2])


def check(case, args, output_dir):
    name, path, language = case
    schema_path = ROOT / path
    schema = json.loads(schema_path.read_text(encoding="utf-8-sig"))
    Draft202012Validator.check_schema(schema)
    validator = GenerationValidator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER)
    args_list = [sys.executable, str(ROOT / "generate.py"), str(schema_path), "--language", language,
                 "--count", str(args.count), "--seed", "42", "--reference-date", "2026-01-01"]
    sample = output_dir / f"{name}.jsonl"
    args_list.extend(("--format", "jsonl", "--out", str(sample)))
    if args.mode == "quick" or (args.mode == "release" and case == QUICK[0]):
        args_list.extend(("--model", str(output_dir / "intentionally-absent.gguf")))
    else:
        if args.shared_facts or (args.mode == "release" and case == SHARED):
            args_list.append("--shared-facts")
        for option in ("model", "adapter", "runner", "server_runner", "device"):
            value = getattr(args, option)
            if value is not None:
                args_list.extend(("--" + option.replace("_", "-"), str(value)))
    trace = output_dir / f"{name}.attempts.jsonl"
    if args.mode == "release":
        args_list[1:2] = [str(ROOT / "tools/trace_generate.py"), str(trace)]
    started = perf_counter()
    result = subprocess.run(args_list, cwd=ROOT, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", timeout=args.timeout,
                            env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    if args.mode != "quick" and result.stderr:
        sample.with_suffix(".stderr.log").write_text(result.stderr, encoding="utf-8")
    records = [json.loads(line) for line in sample.read_text(encoding="utf-8").splitlines()] if sample.exists() else []
    for index, record in enumerate(records, 1):
        error = next(validator.iter_errors(record), None)
        if error is not None:
            raise ValueError(f"record {index}, {error.json_path}: {error.message}")
    if args.mode == "release":
        calls = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
        retries = sum(bool(call["previous_validation_error"]) for call in calls)
        print(f"{name}: {len(records)}/{args.count} valid, {perf_counter() - started:.1f}s, "
              f"{len(calls)} model calls, {retries} retries", flush=True)
    if result.returncode:
        reason = result.stderr.strip().splitlines()
        raise ValueError(f"{len(records)}/{args.count} valid; " +
                         (reason[-1] if reason else f"CLI exit {result.returncode}"))
    if len(records) != args.count:
        raise ValueError(f"Expected {args.count} records, received {len(records)}")
    return len(records)


def run(args, directory):
    cases = {"quick": QUICK, "release": RELEASE,
             "model": MODEL + ((SHARED,) if args.shared_facts else ())}[args.mode]
    failures = 0
    valid = 0
    for case in cases:
        try:
            valid += check(case, args, directory)
        except subprocess.TimeoutExpired as error:
            failures += 1
            if args.mode != "quick" and error.stderr:
                (directory / (case[0] + ".stderr.log")).write_bytes(error.stderr)
            print(f"FAIL {case[0]}: generation timed out after {error.timeout:g}s", file=sys.stderr)
        except (OSError, ValueError, SchemaError) as error:
            failures += 1
            detail = error.message if isinstance(error, SchemaError) else str(error)
            print(f"FAIL {case[0]}: {detail}", file=sys.stderr)
    print(f"{args.mode}: {len(cases) - failures}/{len(cases)} cases passed, {valid} records in passing cases")
    if args.mode != "quick":
        print(f"Samples for language, category/body and speaker review: {directory}")
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("quick", "model", "release"))
    parser.add_argument("--count", type=int)
    parser.add_argument("--timeout", type=float)
    for option in ("model", "adapter", "runner", "server-runner"):
        parser.add_argument("--" + option, type=lambda path: Path(path).resolve())
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"))
    parser.add_argument("--shared-facts", action="store_true", help="Check grouped generation and include the product listing case")
    parser.add_argument("--out-dir", type=Path, help="New directory for model-check samples")
    args = parser.parse_args()
    if args.count is None:
        args.count = 100 if args.mode == "release" else 2
    if args.timeout is None:
        args.timeout = 900 if args.mode == "release" else 90
    if args.count < 1 or args.timeout <= 0:
        parser.error("--count and --timeout must be positive")
    if args.out_dir is not None and args.mode == "quick":
        parser.error("--out-dir requires model or release mode")
    if args.shared_facts and (args.mode != "model" or args.server_runner is None):
        parser.error("--shared-facts requires model mode and --server-runner")
    if args.mode == "release" and args.server_runner is None:
        parser.error("release mode requires --server-runner")
    if args.mode != "quick":
        if args.model is None:
            parser.error("model and release modes require --model")
        if args.out_dir is not None:
            try:
                args.out_dir.mkdir(parents=True, exist_ok=False)
            except OSError as error:
                parser.error(str(error))
            return run(args, args.out_dir.resolve())
        output_root = ROOT / "outputs"
        output_root.mkdir(exist_ok=True)
        return run(args, Path(tempfile.mkdtemp(prefix="codex-check-", dir=output_root)))
    with tempfile.TemporaryDirectory(prefix="schema-quick-") as folder:
        return run(args, Path(folder))


if __name__ == "__main__":
    sys.exit(main())
