"""Compare checkpoints with and without the same compact schema summary."""

import argparse
import json
import runpy
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--previous", required=True)
    parser.add_argument("--new", required=True)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    bench = Path(__file__).resolve().parents[1]
    generate = runpy.run_path(str(bench / "duration-contrast-v1/run.py"))["generate"]
    checks = runpy.run_path(str(bench / "category-checkpoints-v1/run.py"))["checks"]
    dataset = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines()]
    schema_cases = [row for row in dataset if row["split_group"].startswith("schema-context-")]
    category_cases = [row for row in dataset if "analysis" in row]
    assert len(schema_cases) == 16 and len(category_cases) == 96
    requests = []
    for row in schema_cases:
        request = row["request"]
        bare = {key: value for key, value in request.items() if key != "schema_context"}
        requests.extend([dict(row, mode="schema", request=request), dict(row, mode="bare", request=bare)])
    requests.extend(dict(row, mode="category") for row in category_cases)
    lookup = {row["id"]: row for row in category_cases}
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float16, local_files_only=True).to("cuda")
    results = {}
    for label, checkpoint in (("previous", args.previous), ("new", args.new)):
        adapted = PeftModel.from_pretrained(base, checkpoint).eval()
        rows = generate(adapted, tokenizer, requests)
        for row in rows:
            if row["mode"] == "category":
                row["checks"] = checks(lookup[row["id"]], row["value"])
        results[label] = rows
        base = adapted.unload()
        print(f"{label}: {len(rows)} outputs on {torch.cuda.get_device_name(0)}", flush=True)
        args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
