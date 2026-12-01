"""Train a LoRA adapter, convert it to GGUF, and run the repository model check."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def run_stage(name, script, options, directory, report):
    command = [sys.executable, str(script), *map(str, options)]
    print(f"{name}: {directory / (name + '.log')}", flush=True)
    stage = {"command": command, "log": name + ".log"}
    report["stages"][name] = stage
    try:
        with (directory / stage["log"]).open("wb") as log:
            stage["exit_code"] = subprocess.run(
                command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            ).returncode
    except OSError as error:
        stage["error"] = str(error)
        return False
    finally:
        (directory / "run.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    return stage["exit_code"] == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("base", "model", "converter", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    for option in ("data", "test-data", "runner", "server-runner"):
        parser.add_argument("--" + option, type=Path)
    parser.add_argument("--train-device", choices=("auto", "cpu", "cuda", "xpu"), default="auto")
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=90)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.count, args.timeout) < 1:
        parser.error("--steps, --batch-size, --count and --timeout must be positive")
    if args.device == "gpu" and args.server_runner is None:
        parser.error("GPU inference with a LoRA adapter requires --server-runner")
    if not args.base.is_dir():
        parser.error(f"Base model directory does not exist: {args.base}")
    for option in ("model", "converter", "data", "test_data", "runner", "server_runner"):
        path = getattr(args, option)
        if path is not None and not path.is_file():
            parser.error(f"File does not exist: {path}")

    directory = args.out.resolve()
    try:
        directory.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        parser.error(str(error))
    adapter = directory / "adapter"
    gguf = directory / "adapter.gguf"
    train_options = [
        "--base", args.base.resolve(), "--out", adapter, "--device", args.train_device,
        "--precision", args.precision, "--steps", args.steps, "--batch-size", args.batch_size,
    ]
    check_options = [
        "model", "--model", args.model.resolve(), "--adapter", gguf, "--device", args.device,
        "--count", args.count, "--timeout", args.timeout, "--out-dir", directory / "samples",
    ]
    for options, names in ((train_options, ("data", "test_data")),
                           (check_options, ("runner", "server_runner"))):
        for name in names:
            path = getattr(args, name)
            if path is not None:
                options.extend(("--" + name.replace("_", "-"), path.resolve()))
    report = {"stages": {}, "metrics": "adapter/metrics.json", "samples": "samples",
              "semantic_review": "manual_pending"}
    stages = (
        ("train", ROOT / "training/train.py", train_options),
        ("convert", args.converter.resolve(),
         ["--base", args.base.resolve(), "--outtype", "f16", "--outfile", gguf, adapter]),
        ("check", ROOT / "tools/check.py", check_options),
    )
    for name, script, options in stages:
        if not run_stage(name, script, options, directory, report):
            print(f"{name} failed. See {directory / 'run.json'}", file=sys.stderr)
            return 1
    print(f"Schema check passed. Review language, category/body agreement and speaker in {directory / 'samples'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
