"""Compare existing field and grouped generation against grouped-ticket fine-tuning."""

import argparse
import json
import random
import sys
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "previous", "candidate", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--runner", type=Path, help="Use llama-server with GGUF paths")
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--count", type=int, default=10, help="Records per seed and language")
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.runner is None:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
        base = AutoModelForCausalLM.from_pretrained(args.base, local_files_only=True, dtype=torch.float16).to("cuda")
    for mode, adapter in (("field", args.previous), ("group", args.previous), ("trained-group", args.candidate)):
        stack = ExitStack()
        if args.runner is not None:
            llama = stack.enter_context(load_server_backend(args.runner.resolve(), args.base.resolve(),
                                                            adapter.resolve(), "gpu", format_messages=example_messages))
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
                for seed in args.seed or (42, 123, 314):
                    rng = random.Random(seed)
                    for index in range(args.count):
                        facts = {"category": ("account", "delivery", "refund")[index % 3],
                                 "priority": rng.choice(("low", "normal", "high")), "resolution": None}
                        started = perf_counter()
                        row = {"seed": seed, "index": index, "facts": facts}
                        try:
                            record = trial(run, schema, facts, ("subject", "message"), language,
                                           rng.randrange(2**31 - 3), mode != "field")
                            error = next(validator.iter_errors(record), None)
                            if error:
                                raise ValueError(error.message)
                            row.update(record=record, checks=checks("support-ticket", record, schema, language))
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
