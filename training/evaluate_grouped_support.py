"""Compare existing field and grouped generation against grouped-ticket fine-tuning."""

import argparse
import json
import random
import re
import sys
from copy import deepcopy
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from schema_generator.value_generator import GenerationValidator
from schema_generator.llama_server_backend import load_server_backend
from tools.compare_grouped import checks, trial
from training.train import example_messages
from training.grouped_support import grouped_request


HOLDOUT = {
    "ko": {
        "account": ("2단계 인증 앱에서 생성한 코드의 시간이 맞지 않는 로그인 문제를 다룹니다.", r"인증|코드"),
        "delivery": ("수령지 우편번호가 잘못되어 택배가 다른 지역으로 이동한 상황을 다룹니다.", r"우편번호|다른 지역"),
        "refund": ("연장 보증 서비스가 이중 청구되어 한 건의 환불을 요청하는 상황을 다룹니다.", r"보증|이중"),
    },
    "en": {
        "account": ("The customer's authenticator app generates codes with the wrong time.", r"authenticator|code"),
        "delivery": ("The wrong postal code sent the parcel to a different area.", r"postal code|zip code|wrong area"),
        "refund": ("An extended warranty was billed twice and one charge should be refunded.", r"warranty|twice|duplicate"),
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--unadapted", action="store_true", help="Evaluate grouped generation without a LoRA adapter")
    parser.add_argument("--compare-adapters", action="store_true", help="Compare base and two LoRAs in grouped mode")
    parser.add_argument("--heldout-seed", type=int, help="Add six runs per language on held-out issue descriptions")
    parser.add_argument("--runner", type=Path, help="Use llama-server with GGUF paths")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--count", type=int, default=10, help="Records per seed and language")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    if args.compare_adapters:
        if not all((args.runner, args.previous, args.candidate)) or args.unadapted:
            parser.error("--compare-adapters requires --runner, --previous and --candidate")
        modes = (("unadapted-group", None), ("previous-group", args.previous), ("trained-group", args.candidate))
    elif args.unadapted:
        if args.runner is None:
            parser.error("--unadapted requires --runner")
        modes = (("unadapted-group", None),)
    elif args.previous is not None and args.candidate is not None:
        modes = (("field", args.previous), ("group", args.previous), ("trained-group", args.candidate))
    elif args.candidate is not None:
        modes = (("trained-group", args.candidate),)
    else:
        parser.error("Specify --candidate or use --unadapted")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.runner is None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
        base = AutoModelForCausalLM.from_pretrained(args.base, local_files_only=True, dtype=torch.float16).to("cuda")
    for mode, adapter in modes:
        stack = ExitStack()
        if args.runner is not None:
            llama = stack.enter_context(load_server_backend(args.runner.resolve(), args.base.resolve(),
                                                            adapter.resolve() if adapter else None, "gpu",
                                                            format_messages=example_messages))
        else:
            model = PeftModel.from_pretrained(base, adapter).eval()

        def run(request, seed, *, output_schema=None):
            if output_schema is not None:
                context = {key: request["context"][key] for key in ("category", "priority")}
                request = grouped_request(output_schema, context, request["output_language"])
            if args.runner is not None:
                return llama(request, seed, output_schema=output_schema)
            messages = example_messages(request)
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to("cuda")
            torch.manual_seed(seed)
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=144, do_sample=True, temperature=0.4,
                                           pad_token_id=tokenizer.eos_token_id)
            raw = tokenizer.decode(generated[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
            value, _ = json.JSONDecoder().raw_decode(raw.lstrip())
            if output_schema is None and not isinstance(value, str):
                raise ValueError("Expected a JSON string")
            return value

        for language in ("ko", "en"):
            schema = json.loads((ROOT / f"training/test/schemas/support-ticket.{language}.schema.json").read_text(encoding="utf-8"))
            validator = GenerationValidator(schema)
            totals = {"complete": 0, "screened": 0, "seconds": 0}
            with (args.out / f"{mode}-{language}.jsonl").open("w", encoding="utf-8") as output:
                trials = [(seed, args.count, False) for seed in args.seed or (42, 123, 314)]
                if args.heldout_seed is not None:
                    trials.append((args.heldout_seed, 6, True))
                for seed, count, heldout in trials:
                    rng = random.Random(seed)
                    for index in range(count):
                        facts = {"category": ("account", "delivery", "refund")[index % 3],
                                 "priority": rng.choice(("low", "normal", "high")), "resolution": None}
                        started = perf_counter()
                        row = {"seed": seed, "index": index, "facts": facts}
                        trial_schema = schema
                        if heldout:
                            row["heldout"] = True
                            note, pattern = HOLDOUT[language][facts["category"]]
                            trial_schema = deepcopy(schema)
                            for field in ("subject", "message"):
                                trial_schema["properties"][field]["description"] += " " + note
                        try:
                            record = trial(run, trial_schema, facts, ("subject", "message"), language,
                                           rng.randrange(2**31 - 3), mode != "field")
                            error = next(validator.iter_errors(record), None)
                            if error:
                                raise ValueError(error.message)
                            row.update(record=record, checks=checks("support-ticket", record, schema, language))
                            if heldout:
                                row["checks"]["heldout_issue"] = bool(re.search(pattern, record["message"], re.I))
                            totals["complete"] += 1
                            totals["screened"] += all(row["checks"].values())
                        except (RuntimeError, ValueError) as error:
                            row["error"] = str(error)
                        row["seconds"] = round(perf_counter() - started, 3)
                        totals["seconds"] += row["seconds"]
                        output.write(json.dumps(row, ensure_ascii=False) + "\n")
                        output.flush()
            print(mode, language, totals, flush=True)
        stack.close()
        if args.runner is None:
            base = model.unload()


if __name__ == "__main__":
    main()
