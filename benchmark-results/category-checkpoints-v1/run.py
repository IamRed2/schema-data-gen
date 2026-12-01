"""Evaluate the saved, pre-expansion EXAONE checkpoints on the new category set."""

import argparse
import json
import re
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

import torch
from jsonschema import Draft202012Validator
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCAL = ROOT / ".training"
sys.path.insert(0, str(ROOT))

from schema_generator.value_generator import INSTRUCTIONS

MODELS = {
    "fp32_lora": "exaone-lora-fp32-controlled-v1",
    "bf16_lora": "exaone-lora-bf16-v1",
    "hybrid": "exaone-hybrid-smoke-v1",
}


def contains(text, value):
    return str(value).casefold() in text


def checks(case, value):
    request = case["request"]
    meta = case["analysis"]
    context = request["context"]
    text = " ".join(value.casefold().split()) if isinstance(value, str) else ""
    korean = request["output_language"] == "Korean"
    hangul = bool(re.search("[가-힣]", text))
    schema_ok = Draft202012Validator(request["field_schema"]).is_valid(value)
    language_ok = hangul if korean else bool(re.search("[a-z]", text)) and not hangul
    category, variant = meta["category"], meta["variant"]

    if category == "temporal_role":
        active = meta["focus_keys"][0]
        inactive = "closes_on" if active == "opens_on" else "opens_on"

        def matches(key):
            day = date.fromisoformat(context[key])
            if korean:
                forms = (context[key], f"{day.year}년 {day.month}월 {day.day}일", f"{day.month}월 {day.day}일")
            else:
                forms = (context[key], day.strftime("%B") + f" {day.day}", day.strftime("%b") + f" {day.day}")
            return any(contains(text, form) for form in forms)

        cue = ((r"시작|개시" if variant == 1 else r"마감|까지|종료") if korean
               else (r"\b(open\w*|start\w*|begin\w*)\b" if variant == 1
                     else r"\b(due|deadline|clos\w*|by)\b"))
        content = matches(active) and not matches(inactive) and bool(re.search(cue, text))
    elif category == "quantity_unit":
        amount = context[meta["focus_keys"][0]]
        unit = str(context["unit"]).casefold()
        content = bool(re.search(rf"(?<![\d.]){amount}(?:\.0+)?\s*{re.escape(unit)}(?![a-z])", text))
        cue = ((r"남|잔량" if variant == 1 else r"정격|최대|전체") if korean
               else (r"\b(remain\w*|left)\b" if variant == 1 else r"\b(rated|capacity|total)\b"))
        content = content and bool(re.search(cue, text))
    elif category == "speaker_role":
        cue = ((r"어디|받을 수 있|알려.*나요" if variant == 1 else r"승인(?:되|했|완료)")
               if korean else (r"\b(where|could you|can i)\b" if variant == 1 else r"\bapproved\b"))
        content = contains(text, context["item_name"]) and bool(re.search(cue, text))
    elif category == "state_polarity":
        expected = context["current_enabled" if variant == 1 else "requested_enabled"]
        if korean:
            positive, negative = r"켜|(?<!비)활성화", r"꺼|끄|비활성화"
            role = r"현재|설정" if variant == 1 else r"요청"
            request_cue = r"요청"
        else:
            positive, negative = r"\benabl\w*\b|\bturn(?:ed)? on\b", r"\bdisabl\w*\b|\bturn(?:ed)? off\b"
            role = r"current|setting|\bis\b" if variant == 1 else r"request"
            request_cue = r"request"
        expected_cue, opposite = (positive, negative) if expected else (negative, positive)
        content = (contains(text, context["feature"]) and bool(re.search(role, text))
                   and bool(re.search(expected_cue, text)) and not re.search(opposite, text)
                   and (variant != 1 or not re.search(request_cue, text)))
    elif category == "fact_selection":
        focus = meta["focus_keys"][0]
        other = "return_location" if variant == 1 else "pickup_location"
        cue = ((r"수령|받" if variant == 1 else r"반납") if korean
               else (r"\b(collect\w*|pick\s+up)\b" if variant == 1 else r"\breturn\w*\b"))
        content = (contains(text, context[focus]) and not contains(text, context[other])
                   and bool(re.search(cue, text)))
    else:
        content = text == case["target"].casefold()
    return {"schema": schema_ok, "language": language_ok, "content_proxy": bool(content)}


@torch.inference_mode()
def sample(model, tokenizer, rows, batch_size):
    model.eval()
    outputs = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "system", "content": INSTRUCTIONS},
                 {"role": "user", "content": json.dumps(row["request"], ensure_ascii=False) + "\n/no_think"}],
                tokenize=False, add_generation_prompt=True,
            ) for row in batch
        ]
        inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt")
        tokens = model.generate(**inputs, max_new_tokens=48, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        decoded = tokenizer.batch_decode(tokens[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        for case, raw in zip(batch, decoded, strict=True):
            try:
                value = json.loads(raw.strip())
            except ValueError:
                value = None
            metrics = checks(case, value)
            outputs.append({"id": case["id"], "analysis": case["analysis"],
                            "language": case["request"]["output_language"], "reference": case["target"],
                            "raw": raw.strip(), "checks": metrics, "pass": all(metrics.values())})
        print(f"  {len(outputs)}/{len(rows)}", flush=True)
    return outputs


def tally(rows):
    groups = defaultdict(list)
    pairs = defaultdict(list)
    for row in rows:
        groups[row["analysis"]["category"]].append(row)
        pairs[row["analysis"]["pair_id"], row["language"]].append(row["pass"])
    return {
        "passed": sum(row["pass"] for row in rows),
        "total": len(rows),
        "schema": sum(row["checks"]["schema"] for row in rows),
        "pairs": sum(len(pair) == 2 and all(pair) for pair in pairs.values()),
        "pair_total": len(pairs),
        "by_category": {key: sum(row["pass"] for row in values) for key, values in groups.items()},
        "by_language": {language: sum(row["pass"] and row["language"] == language for row in rows)
                        for language in ("Korean", "English")},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    torch.set_num_threads(6)
    dataset = ROOT / "training/test/values.jsonl"
    rows = [row for row in map(json.loads, dataset.read_text(encoding="utf-8").splitlines()) if "analysis" in row]
    assert len(rows) == 96
    for row in rows:
        assert all(checks(row, row["target"]).values()), row["id"]
    source = LOCAL / "exaone-base"
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True, padding_side="left")
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.float32, local_files_only=True)
    results = {}
    for label, name in MODELS.items():
        print(label, flush=True)
        folder = LOCAL / name
        if label == "hybrid":
            patch = load_file(folder / "updated-blocks.safetensors")
            assert not model.load_state_dict(patch, strict=False).unexpected_keys
        adapted = PeftModel.from_pretrained(model, folder)
        outputs = sample(adapted, tokenizer, rows, args.batch_size)
        results[label] = {"summary": tally(outputs), "rows": outputs}
        print(results[label]["summary"], flush=True)
        (HERE / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        model = adapted.unload()


if __name__ == "__main__":
    main()
