"""Compare full and oracle-selected duration context with one EXAONE checkpoint."""

import argparse
import json
import runpy
import sys
from pathlib import Path

import torch
from jsonschema import Draft202012Validator
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from schema_generator.value_generator import INSTRUCTIONS
from schema_generator.context_selection import select_context

ROLES = {
    "original_estimate_days": ("기존 예상 기간", "original estimated duration"),
    "additional_days": ("기존 예상 대비 추가 소요 기간", "extra duration beyond the original estimate"),
    "total_days": ("변경 후 전체 소요 기간", "revised total duration"),
}
DOMAINS = {
    "poster": ("포스터 인쇄", "Poster printing", ((5, 2), (2, 5))),
    "framing": ("액자 제작", "Picture framing", ((6, 3), (3, 6))),
}
UNSEEN_DOMAINS = {
    "furniture": ("가구 복원", "Furniture restoration", ((8, 3), (3, 8))),
    "archive": ("기록물 디지털화", "Archive digitization", ((10, 4), (4, 10))),
}


def requests(domains=DOMAINS, modes=("full", "oracle")):
    for domain, (ko, en, periods) in domains.items():
        for variant, (original, extra) in enumerate(periods, 1):
            facts = dict(original_estimate_days=original, additional_days=extra, total_days=original + extra)
            for language, subject, index in (("Korean", ko, 0), ("English", en, 1)):
                group = f"{domain}-{variant}-{language}"
                for key, labels in ROLES.items():
                    role = labels[index]
                    description = (f"{subject} 진행 안내. {role}을 일 단위로 전달하는 한 문장."
                                   if index == 0 else f"{subject} update in one sentence stating the {role} in days.")
                    schema = {"type": "string", "minLength": 8, "maxLength": 160, "description": description}
                    common = {"field_name": "message", "path": "$.message", "field_schema": schema,
                              "target_type": "string", "output_language": language}
                    for mode in modes:
                        context = dict(facts) if mode in {"full", "full_role"} else {key: facts[key]}
                        if mode in {"full_role", "oracle"}:
                            context["selected_duration_role"] = role
                        yield dict(group=group, role=key, expected_days=facts[key], mode=mode,
                                   request=dict(common, context={"work_item": subject, **context}))


@torch.inference_mode()
def generate(model, tokenizer, rows):
    results = []
    for start in range(0, len(rows), 8):
        batch = rows[start:start + 8]
        prompts = [
            tokenizer.apply_chat_template(
                [{"role": "system", "content": INSTRUCTIONS},
                 {"role": "user", "content": json.dumps(row["request"], ensure_ascii=False) + "\n/no_think"}],
                tokenize=False, add_generation_prompt=True,
            ) for row in batch
        ]
        inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        tokens = model.generate(**inputs, max_new_tokens=64, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        values = tokenizer.batch_decode(tokens[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        for row, raw in zip(batch, values, strict=True):
            try:
                value = json.loads(raw.strip())
            except ValueError:
                value = None
            valid = Draft202012Validator(row["request"]["field_schema"]).is_valid(value)
            results.append(dict(row, raw=raw.strip(), value=value, schema_valid=valid))
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--factorial", action="store_true")
    parser.add_argument("--validation-data", type=Path)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    backbone = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float16, local_files_only=True).to("cuda")
    model = PeftModel.from_pretrained(backbone, args.adapter).eval()
    modes = ("full", "full_role", "selected", "oracle") if args.factorial else ("full", "oracle")
    if args.validation_data:
        rows = list(requests(UNSEEN_DOMAINS, modes=("full",)))
        for row in list(rows):
            request = row["request"]
            context = select_context(request["field_schema"], request["context"], request["output_language"])
            rows.append(dict(row, mode="automatic", request=dict(request, context=context)))
        duration = generate(model, tokenizer, rows)
        checks = runpy.run_path(str(Path(__file__).resolve().parents[1] / "category-checkpoints-v1/run.py"))["checks"]
        cases = [case for case in map(json.loads, args.validation_data.read_text(encoding="utf-8").splitlines())
                 if "analysis" in case]
        assert len(cases) == 96
        regression = []
        for case in cases:
            request = case["request"]
            context = select_context(request["field_schema"], request["context"], request["output_language"])
            regression.append(dict(id=case["id"], mode="full", request=request))
            if context != request["context"]:
                regression.append(dict(id=case["id"], mode="automatic", request=dict(request, context=context)))
        evaluated = generate(model, tokenizer, regression)
        by_id = {case["id"]: case for case in cases}
        for row in evaluated:
            row["checks"] = checks(by_id[row["id"]], row["value"])
        rows = {"duration": duration, "regression": evaluated}
    else:
        rows = generate(model, tokenizer, list(requests(modes=modes)))
    args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    count = sum(map(len, rows.values())) if isinstance(rows, dict) else len(rows)
    print(f"{count} outputs generated on {torch.cuda.get_device_name(0)}")


if __name__ == "__main__":
    main()
