"""Evaluate reference selection and rendering on unseen-domain field prompts."""

import argparse
import json
import sys
from pathlib import Path

import torch
from jsonschema import Draft202012Validator
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

from schema_generator.fact_templates import FACT_TEMPLATE_TASK, TEMPLATE_INSTRUCTIONS, render_fact_template
from schema_generator.value_generator import decode_value
from training.train import load_examples


@torch.inference_mode()
def evaluate(model, tokenizer, cases):
    rows = []
    for offset in range(0, len(cases), 8):
        batch = cases[offset:offset + 8]
        messages = [[
            {"role": "system", "content": TEMPLATE_INSTRUCTIONS},
            {"role": "user", "content": json.dumps(case["request"], ensure_ascii=False) + "\n/no_think"},
        ] for case in batch]
        prompts = [tokenizer.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
                   for message in messages]
        inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        outputs = model.generate(**inputs, max_new_tokens=96, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        completions = tokenizer.batch_decode(outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        for case, completion in zip(batch, completions, strict=True):
            request = case["request"]
            row = {"id": case["id"], "language": request["output_language"], "field": request["field_name"],
                   "description": request["field_schema"]["description"],
                   "candidates": request["template_candidates"],
                   "expected_reference": case["expected_reference"], "expected_template": case["target"],
                   "raw_output": completion, "correct_reference": False}
            try:
                template = decode_value(completion)
                key, value = render_fact_template(template, request["template_candidates"])
                row.update(template=template, selected_reference=key, rendered_value=value,
                           correct_reference=key == case["expected_reference"],
                           schema_valid=Draft202012Validator(request["field_schema"]).is_valid(value))
            except ValueError as error:
                row["error"] = str(error)
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    cases = [case for case in load_examples(PROJECT_DIR / "training/test/values.jsonl")
             if case["request"].get("task") == FACT_TEMPLATE_TASK]
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float16, local_files_only=True).to("cuda")
    model = PeftModel.from_pretrained(base, args.adapter).eval()
    rows = evaluate(model, tokenizer, cases)
    args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Correct reference: {sum(row['correct_reference'] for row in rows)}/{len(rows)}")


if __name__ == "__main__":
    main()
