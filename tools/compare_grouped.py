"""Compare sequential and grouped text generation with identical structured facts."""

import argparse
import json
import random
import re
import sys
import tempfile
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from schema_generator.llama_server_backend import load_server_backend
from schema_generator.schema_context import summarize_schema
from schema_generator.speaker import SPEAKER_INSTRUCTION, validate_customer_message, validate_support_topic
from schema_generator.value_generator import GenerationValidator


TOPICS = {
    "account": r"계정|로그인|비밀번호|가입|인증|account|password|verification|login|sign.in",
    "refund": r"환불|반품|refund|return",
    "delivery": r"배송|택배|배달|deliver|shipping|parcel",
}

DELIVERY_CONTEXT = re.compile(
    r"\b(?:packages?|tracking(?: number| information)?|order (?:status|tracking)|"
    r"track (?:my|our|the) order|wrong (?:postal|zip) code|"
    r"where (?:is|are) (?:my|our|the) (?:order|package)s?)\b", re.I,
)


def checks(case, row, schema, language):
    if case == "purchase-order":
        note = row["customer_note"]
        address = row["shipping_address"]
        quantities_match = True
        for item in row["items"]:
            name = re.escape(item["product_name"])
            mentions = re.findall(r"\b(\d+)\s+" + name + r"|" + name + r"\s*[x×]\s*(\d+)\b", note, re.I)
            quantities_match &= all(int(before or after) == item["quantity"] for before, after in mentions)
        return {"address_explicit": all(v.casefold() in note.casefold() for v in address.values()),
                "delivery_request": bool(re.search(r"\b(?:please|could you|can you|leave|leave it)\b", note, re.I)),
                "explicit_quantity_matches": quantities_match}
    subject, body, category = row["subject"], row["message"], row["category"]
    try:
        validate_customer_message(body, schema["properties"]["message"]["description"])
        validate_support_topic(body, schema["properties"]["message"]["description"], row, language)
        customer = True
    except ValueError:
        customer = False
    def matches_category(value):
        return bool(re.search(TOPICS[category], value, re.I)
                    or (category == "delivery" and language == "en" and DELIVERY_CONTEXT.search(value)))

    return {"category_in_both": all(matches_category(value) for value in (subject, body)),
            "customer_and_known_topic_rules": customer,
            "language_script": (all(re.search("[가-힣]", value) for value in (subject, body)) if language == "ko"
                                else not any(re.search("[가-힣]", value) for value in (subject, body)))}


def trial(run, schema, facts, fields, language, seed, grouped):
    result = dict(facts)
    properties = schema["properties"]
    for target in (fields,) if grouped else ((name,) for name in fields):
        if grouped:
            output = {"type": "object", "properties": {name: properties[name] for name in target},
                      "required": list(target), "additionalProperties": False}
            request = {"fields": output["properties"], "context": result,
                       "output_language": {"ko": "Korean", "en": "English"}[language],
                       "instruction": "Return a JSON object with only the requested fields. Use the same situation "
                                      "across fields. For a customer inquiry, write directly as the customer and "
                                      "request a concrete action. Preserve supplied facts."}
        else:
            name, = target
            request = {"field_name": name, "path": f"$.{name}", "field_schema": properties[name],
                       "target_type": "string", "context": dict(result),
                       "output_language": {"ko": "Korean", "en": "English"}[language]}
            if name == "message" and "subject" in fields:
                request["speaker_instruction"] = SPEAKER_INSTRUCTION[language]
        request["schema_context"] = summarize_schema(schema)
        for attempt in range(3):
            try:
                response = run(request, seed + attempt, **({"output_schema": output} if grouped else {}))
                if not grouped:
                    response = {name: response}
                validation = GenerationValidator(output if grouped else properties[name])
                error = next(validation.iter_errors(response if grouped else response[name]), None)
                if error:
                    raise ValueError(error.message)
                for key in target:
                    desc = properties[key]["description"]
                    context = result | response
                    validate_support_topic(response[key], desc, context, language)
                    if key == "message":
                        validate_customer_message(response[key], desc)
                result.update(response)
                break
            except (RuntimeError, ValueError) as error:
                request["previous_validation_error"] = str(error)
        else:
            raise ValueError(request["previous_validation_error"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("exaone-field", "exaone-group", "qwen-group"))
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seed", type=int, action="append")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    seeds = tuple(dict.fromkeys(args.seed or (42, 123, 314)))
    root = ROOT / "outputs"
    root.mkdir(exist_ok=True)
    folder = args.resume or Path(tempfile.mkdtemp(prefix=f"grouped-{args.variant}-", dir=root))
    if args.resume and (not folder.is_dir() or not folder.name.startswith(f"grouped-{args.variant}-")):
        parser.error("--resume must point to an existing folder for this variant")
    print(folder, flush=True)
    exaone = args.variant.startswith("exaone")
    grouped = args.variant.endswith("group")
    model = ROOT / ".training" / ("exaone-4.0-1.2b-q4.gguf" if exaone else "qwen3.5-2b-q4km.gguf")
    adapter = ROOT / "models/exaone-operational-v1-lora.gguf" if exaone else None
    runner = ROOT / ".training/llama-vulkan/llama-server.exe"
    format_messages = (lambda request: [{"role": "user", "content": json.dumps(request, ensure_ascii=False)}]) if grouped else None
    with load_server_backend(runner, model, adapter, "gpu", format_messages=format_messages) as run:
        for case, language in (("support-ticket", "ko"), ("support-ticket", "en"), ("purchase-order", "en")):
            schema = json.loads((ROOT / f"training/test/schemas/{case}.{language}.schema.json").read_text(encoding="utf-8"))
            validator = GenerationValidator(schema)
            fields = ("subject", "message") if case == "support-ticket" else ("customer_note",)
            path = folder / f"{case}.{language}.jsonl"
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
            finished = {(row["seed"], row["index"]) for row in records}
            expected = {(seed, index) for seed in seeds for index in range(args.count)}
            if len(finished) != len(records) or not finished <= expected:
                parser.error(f"{path.name} does not match the requested seeds and count")
            with path.open("a", encoding="utf-8") as stream:
                for seed in seeds:
                    rng = random.Random(seed)
                    for index in range(args.count):
                        if case == "support-ticket":
                            facts = {"category": tuple(TOPICS)[index % 3], "priority": rng.choice(("low", "normal", "high")),
                                     "resolution": None}
                        else:
                            facts = {"currency": "USD", "status": "paid",
                                     "items": [{"product_name": "Travel Mug", "quantity": rng.randint(1, 8), "unit_price": 12.5}],
                                     "shipping_address": {"street_address": f"{100 + index} Cedar Street", "city": "Raleigh"}}
                        entry = {"seed": seed, "index": index, "facts": facts}
                        sample_seed = rng.randrange(2**31 - 3)
                        if (seed, index) in finished:
                            continue
                        start = perf_counter()
                        try:
                            row = trial(run, schema, facts, fields, language, sample_seed, grouped)
                            error = next(validator.iter_errors(row), None)
                            if error:
                                raise ValueError(error.message)
                            entry.update(record=row, checks=checks(case, row, schema, language))
                        except (ValueError, RuntimeError) as error:
                            entry["error"] = str(error)
                        entry["seconds"] = round(perf_counter() - start, 3)
                        records.append(entry)
                        stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
                        stream.flush()
            successful = [row for row in records if "record" in row]
            print(case, language, f"{len(successful)}/{len(records)}",
                  f"screened={sum(all(row['checks'].values()) for row in successful)}",
                  f"seconds={sum(row['seconds'] for row in records):.2f}", flush=True)


if __name__ == "__main__":
    main()
