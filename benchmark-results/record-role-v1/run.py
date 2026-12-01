"""Compare two adapters through the Python generator on held-out schemas."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import torch
from jsonschema import Draft202012Validator
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

from schema_generator.value_generator import INSTRUCTIONS, decode_value, generate_values
from training.prepare_data import schema_context_record


def main():
    parser = argparse.ArgumentParser()
    for name in ("base", "previous", "new"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--source", type=Path,
                        default=PROJECT_DIR / "training/source/record-role-contrasts.json")
    args = parser.parse_args()
    cases = [case for case in json.loads(args.source.read_text(encoding="utf-8")) if case["split"] == "test"]
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float16, local_files_only=True).to("cuda")
    results = {}
    for label, path in (("previous", args.previous), ("new", args.new)):
        model = PeftModel.from_pretrained(base, path).eval()

        @torch.inference_mode()
        def backend(request, _seed):
            messages = [
                {"role": "system", "content": INSTRUCTIONS},
                {"role": "user", "content": json.dumps(request, ensure_ascii=False) + "\n/no_think"},
            ]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to("cuda")
            output = model.generate(**inputs, max_new_tokens=72, do_sample=False,
                                    pad_token_id=tokenizer.eos_token_id)
            return decode_value(tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True))

        rows = []
        for case in cases:
            for index, example in enumerate(case["examples"], start=1):
                schema = schema_context_record(example, freeze_facts=True)
                validator = Draft202012Validator(schema)
                row = {"domain": case["domain"], "index": index, "language": example["language"],
                       "facts": example["facts"], "descriptions": example["field_descriptions"],
                       "expected": {field: example[field] for field in ("subject", "message")}}
                started = perf_counter()
                try:
                    language = {"Korean": "ko", "English": "en"}[example["language"]]
                    record, = generate_values(validator, 1, language, None, None,
                                              seed=42, backend=backend)
                    validator.validate(record)
                    row["actual"] = {field: record[field] for field in ("subject", "message")}
                except (ValueError, RuntimeError) as error:
                    row["error"] = str(error)
                row["seconds"] = round(perf_counter() - started, 3)
                rows.append(row)
        results[label] = rows
        args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"{label}: {len(rows)} records on {torch.cuda.get_device_name(0)}", flush=True)
        base = model.unload()


if __name__ == "__main__":
    main()
