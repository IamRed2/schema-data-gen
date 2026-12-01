"""Train on an existing Colab session and retrieve the checkpoint into a new run directory."""

import argparse
import json
import shlex
import subprocess
import sys
import uuid
from pathlib import Path
from zipfile import BadZipFile, ZipFile


ROOT = Path(__file__).resolve().parents[1]
INPUTS = (
    "requirements.txt", "training/requirements.txt", "training/train.py",
    "training/train/values.jsonl", "training/test/values.jsonl",
)

REMOTE_SCRIPT = """+set -euo pipefail
cd "$1"
shift
nvidia-smi -L
python3 -m zipfile -e workspace.zip .
uv venv --seed --python "$(command -v python3)" .venv-train
PYTHON=.venv-train/bin/python
"$PYTHON" -m pip install -r training/requirements.txt
"$PYTHON" -m pip check
"$PYTHON" -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
"$PYTHON" - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="LGAI-EXAONE/EXAONE-4.0-1.2B",
    local_dir="/content/models/exaone-base",
    allow_patterns=["*.json", "*.safetensors", "*.model", "*.jinja"],
)
PY
"$PYTHON" -u training/train.py --base /content/models/exaone-base --device cuda --out checkpoint "$@"
"$PYTHON" -m zipfile -c checkpoint.zip checkpoint
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default="schema-train")
    parser.add_argument("--ssh-key", type=Path, default=Path("~/.ssh/id_ed25519_colab"))
    parser.add_argument("--out", type=Path, required=True, help="New local run directory")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--hybrid", action="store_true", help="Train the last block and LoRA on earlier blocks")
    parser.add_argument("--verbose", action="store_true", help="Also stream full Colab logs to the terminal")
    args = parser.parse_args()
    if min(args.steps, args.batch_size) < 1:
        parser.error("--steps and --batch-size must be positive")
    key = args.ssh_key.expanduser().resolve()
    if not key.is_file():
        parser.error(f"SSH key does not exist: {key}")

    directory = args.out.resolve()
    try:
        directory.mkdir(parents=True, exist_ok=False)
    except OSError as error:
        parser.error(str(error))

    remote = "/content/schema-run-" + uuid.uuid4().hex
    report_path = directory / "run.json"
    report = {"session": args.session, "remote_directory": remote, "stages": {},
              "checkpoint": "checkpoint.zip", "metrics": "metrics.json"}
    cli = ["colab", "--auth", "adc"]

    def save_report():
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    def run(stage, command, *options):
        argv = [*cli, command, "-s", args.session, *options]
        log_path = directory / (stage + ".log")
        report["stages"][stage] = {"command": argv, "log": log_path.name}
        save_report()
        print(f"{stage} started", flush=True)
        with log_path.open("w", encoding="utf-8") as log, subprocess.Popen(
            argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        ) as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                if args.verbose:
                    print(line, end="", flush=True)
            code = process.wait()
        report["stages"][stage]["exit_code"] = code
        save_report()
        if code:
            raise RuntimeError(f"{stage} exited with code {code}")
        return log_path

    local_archive = directory / "workspace.zip"
    checkpoint = directory / "checkpoint.zip"
    train_options = ["--steps", str(args.steps), "--batch-size", str(args.batch_size)]
    if args.hybrid:
        train_options.extend(("--last-blocks", "1", "--with-lora"))
    ssh = ("-i", str(key), "--")
    required = ["adapter_config.json", "adapter_model.safetensors", "metrics.json"]
    if args.hybrid:
        required.append("updated-blocks.safetensors")
    try:
        status_log = run("status", "status")
        if f"Session '{args.session}' not found." in status_log.read_text(encoding="utf-8"):
            raise RuntimeError(f"Colab session '{args.session}' is unavailable")
        with ZipFile(local_archive, "x") as archive:
            sources = [ROOT / path for path in INPUTS]
            sources.extend(sorted((ROOT / "schema_generator").rglob("*.py")))
            for path in sources:
                archive.write(path, path.relative_to(ROOT).as_posix())
        run("prepare", "ssh", *ssh, "mkdir", remote)
        run("upload", "upload", str(local_archive), f"{remote}/workspace.zip")
        remote_command = shlex.join(["bash", "-c", REMOTE_SCRIPT, "colab-train", remote, *train_options])
        run("train", "ssh", *ssh, remote_command)
        run("download", "download", f"{remote}/checkpoint.zip", str(checkpoint))
        with ZipFile(checkpoint) as archive:
            for name in required:
                if archive.getinfo("checkpoint/" + name).file_size == 0:
                    raise ValueError(f"Empty checkpoint member: {name}")
            invalid = archive.testzip()
            if invalid:
                raise ValueError(f"Corrupt checkpoint member: {invalid}")
            metrics = json.loads(archive.read("checkpoint/metrics.json"))
            if metrics.get("steps") != args.steps:
                raise ValueError("Checkpoint metrics do not match the requested step count")
        (directory / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    except (OSError, RuntimeError, ValueError, KeyError, BadZipFile) as error:
        report["error"] = str(error)
        save_report()
        print(f"Colab run failed: {error}. See {report_path}", file=sys.stderr)
        return 1
    report["status"] = "complete"
    save_report()
    print(f"Checkpoint: {checkpoint}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
