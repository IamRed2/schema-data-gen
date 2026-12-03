"""Compare Gemma input formats with fixed facts and constrained outputs."""

import argparse
import json
import random
import re
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from schema_generator.llama_server_backend import load_server_backend
from schema_generator.schema_context import summarize_schema
from schema_generator.speaker import validate_customer_message, validate_support_topic
from schema_generator.value_generator import GenerationValidator
from training.evaluate_shared_facts import CASES

MODES = ("current", "compact-json", "sections")
PRODUCTS = (
    ("electronics", "Wireless headphones", "Active noise cancellation", r"headphones|headset", r"noise.cancel"),
    ("electronics", "Wireless keyboard", "Rechargeable battery", r"keyboard", r"recharg"),
    ("sports", "Running shoes", "Reflective trim", r"shoes|trainers", r"reflect"),
    ("home", "Desk lamp", "Adjustable brightness", r"lamp", r"bright|dimm"),
)


def messages(request):
    mode = request["_format"]
    if mode == "current":
        payload = {key: value for key, value in request.items() if key != "_format"}
        content = json.dumps(payload, ensure_ascii=False)
    else:
        payload = {"output_language": request["output_language"], "context": request["context"],
                   "fields": {key: value["description"] for key, value in request["fields"].items()}}
        if "previous_validation_error" in request:
            payload["previous_validation_error"] = request["previous_validation_error"]
        if mode == "compact-json":
            content = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        else:
            content = (
                f"Output language: {payload['output_language']}\n\n"
                "Shared facts\n" + "\n".join(f"- {k}: {v}" for k, v in payload["context"].items())
                + "\n\nFields to generate\n" + "\n".join(f"- {k}: {v}" for k, v in payload["fields"].items())
            )
            if "previous_validation_error" in payload:
                content += f"\n\nPrevious validation error\n{payload['previous_validation_error']}"
    # Hold this suffix fixed to isolate input representation.
    return [{"role": "system", "content": ""}, {"role": "user", "content": content + "\n/no_think"}]


def examples(seed):
    sampler = random.Random(seed)
    for name, language, cases in (("support-ticket.ko", "ko", CASES["ko"]),
                                  ("support-ticket.en", "en", CASES["en"]),
                                  ("product-listing.en", "en", PRODUCTS)):
        schema = json.loads((ROOT / f"training/test/schemas/{name}.schema.json").read_text(encoding="utf-8"))
        ticket = name.startswith("support")
        original = ("subject", "message") if ticket else ("product_name", "description")
        for index, (category, issue, action, issue_pattern, action_pattern) in enumerate(cases):
            renamed = index % 2 == 1
            fields = ("headline", "customer_note" if ticket else "catalog_copy") if renamed else original
            field_specs = {key: dict(schema["properties"][source]) for key, source in zip(fields, original)}
            if renamed:
                suffix = (" 한두 문장으로 간결하게 작성합니다." if language == "ko" else
                          " Keep the text concise and specific.")
                for spec in field_specs.values():
                    spec["description"] += suffix
            schema_properties = {key: value for key, value in schema["properties"].items() if key not in original}
            context = {"category": category}
            if ticket:
                context.update(priority=sampler.choice(("low", "normal", "high")), resolution=None,
                               event=issue, requested_action=action)
            else:
                context.update(item=issue, distinguishing_feature=action, unit_price=49.99, stock_quantity=12)
            yield (name, language, index, renamed, ticket, fields, field_specs, context,
                   issue_pattern, action_pattern, sampler.randrange(2**31 - 3),
                   summarize_schema({**schema, "properties": schema_properties | field_specs,
                                     "required": [*schema_properties, *fields]}))


def evaluate(generate, case, mode, usages):
    name, lang, index, renamed, ticket, fields, specs, context, issue, action, seed, summary = case
    output_schema = {"type": "object", "properties": specs, "required": list(fields), "additionalProperties": False}
    validator = GenerationValidator(output_schema)
    request = {"_format": mode, "task": "shared_text_fields", "path": "$", "fields": specs,
               "context": context, "output_language": {"ko": "Korean", "en": "English"}[lang],
               "schema_context": summary}
    row = {"case": name, "index": index, "renamed": renamed, "seed": seed, "context": context, "attempts": []}
    started = perf_counter()
    for attempt in range(3):
        call = {"seed": seed + attempt, "feedback": request.get("previous_validation_error")}
        row["attempts"].append(call)
        usages.clear()
        try:
            result = generate(request, seed + attempt, output_schema=output_schema)
            call["response"] = result
            error = next(validator.iter_errors(result), None)
            if error:
                raise ValueError(error.message)
            title, body = (result[key] for key in fields)
            if ticket:
                validate_customer_message(body, specs[fields[1]]["description"])
                validate_support_topic(title, specs[fields[0]]["description"], context, lang)
                validate_support_topic(body, specs[fields[1]]["description"], context | {"subject": title}, lang)
            if len(body) >= specs[fields[1]]["maxLength"] - 3 and not body.rstrip().endswith((".", "!", "?", "。", "！", "？")):
                raise ValueError("Finish the body in a complete sentence before the length limit.")
            row["record"] = result
            row["facts_match"] = bool(re.search(issue, title, re.I) and re.search(issue, body, re.I)
                                      and re.search(action, body, re.I))
            row["language_match"] = (bool(re.search("[가-힣]", title)) and bool(re.search("[가-힣]", body))
                                     if lang == "ko" else not bool(re.search("[가-힣]", title + body)))
            break
        except (ValueError, RuntimeError) as exc:
            request["previous_validation_error"] = str(exc)
            call["error"] = str(exc)
        finally:
            if usages:
                call["prompt_tokens"] = usages[-1].get("prompt_tokens")
    row["seconds"] = round(perf_counter() - started, 3)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("base", "runner", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    usages = []
    results = {mode: [] for mode in MODES}
    with load_server_backend(args.runner.resolve(), args.base.resolve(), device=args.device,
                             format_messages=messages, on_usage=usages.append) as generate:
        with (args.out / "samples.jsonl").open("w", encoding="utf-8") as output:
            for index, case in enumerate(examples(args.seed)):
                for mode in MODES[index % 3:] + MODES[:index % 3]:
                    row = evaluate(generate, case, mode, usages)
                    results[mode].append(row)
                    print(json.dumps({"mode": mode, **row}, ensure_ascii=False), file=output, flush=True)
    for mode, rows in results.items():
        tokens = [row["attempts"][0].get("prompt_tokens") for row in rows]
        tokens = [value for value in tokens if value is not None]
        print(mode, "cases", len(rows), "accepted", sum("record" in row for row in rows),
              "facts", sum(row.get("facts_match", False) for row in rows),
              "language", sum(row.get("language_match", False) for row in rows),
              "retries", sum(len(row["attempts"]) - 1 for row in rows),
              "median_prompt_tokens", median(tokens) if tokens else "unavailable",
              "median_seconds", round(median(row["seconds"] for row in rows), 3), flush=True)


if __name__ == "__main__":
    main()
