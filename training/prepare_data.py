import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from jsonschema import Draft202012Validator


DATA_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DATA_DIR.parent))

from schema_generator.schema_context import summarize_schema
from schema_generator.fact_templates import fact_template_request, render_fact_template
from schema_generator.speaker import SPEAKER_INSTRUCTION, validate_customer_message
from schema_generator.field_order import generation_order
from schema_generator.context_selection import select_context
from training.operational_data import NYC_SOURCE, USGS_SOURCE, operational_records


def make_row(identifier, group, field, schema, context, language, text):
    return {
        "id": identifier,
        "split_group": group,
        "source": "project-authored",
        "request": {
            "field_name": field, "path": f"$.{field}", "field_schema": schema,
            "target_type": schema["type"], "context": context, "output_language": language,
        },
        "target": text,
    }


def context_rows(schema, record, group, language, identifier, context=None, field="value", path="$"):
    context = {} if context is None else context
    if schema["type"] == "object":
        previous = {}
        for name, child in schema["properties"].items():
            yield from context_rows(
                child, record[name], group, language, identifier, context | previous, name, f"{path}.{name}"
            )
            previous[name] = record[name]
    elif schema["type"] == "array":
        for index, value in enumerate(record):
            yield from context_rows(
                schema["items"], value, group, language, identifier, context, field, f"{path}[{index}]"
            )
    elif schema.get("description"):
        row = make_row(f"{identifier}-{path}", group, field, schema, context, language, record)
        row["request"]["path"] = path
        yield row


def add_category_examples(splits, source_path):
    for dataset in json.loads(source_path.read_text(encoding="utf-8")):
        domain = dataset["domain"]
        group = f"category-{domain}"
        rows = splits[dataset["split"]]
        for index, sample in enumerate(dataset["samples"], 1):
            pair_id = f"{group}-{index}"
            for variant_index, variant in enumerate(sample["variants"], 1):
                form = variant["form"]
                for language in ("Korean", "English"):
                    context = (sample["context_by_language"][language] if "context_by_language" in sample
                               else sample["context"])
                    focus = variant["focus_keys"]
                    if not focus or not set(focus) <= context.keys():
                        raise ValueError(f"{pair_id}: focus keys must exist in the request context")
                    answer = variant[language]
                    schema = {
                        "type": "string", "minLength": 1 if form == "word" else 3,
                        "maxLength": 160 if form == "sentence" else 40,
                        "description": answer["description"],
                    }
                    target = answer["target"]
                    Draft202012Validator(schema).validate(target)
                    if form == "word" and not target.isalpha():
                        raise ValueError(f"{pair_id}: expected a single word")
                    row = make_row(f"{pair_id}-{variant_index}-{language}", group, sample["field"],
                                   schema, context, language, target)
                    row["analysis"] = {
                        "category": dataset["category"], "domain": domain, "form": form,
                        "pair_id": pair_id, "variant": variant_index, "focus_keys": focus,
                    }
                    rows.append(row)


TEMPORAL_ROLES = {
    "opens_on": ("시작일: {value}", "Opening date: {value}"),
    "closes_on": ("종료일: {value}", "Closing date: {value}"),
    "renewal_opens_on": ("갱신 접수 시작일: {value}", "Renewal applications open on {value}"),
    "expires_on": ("라이선스 만료일: {value}", "License expiration date: {value}"),
    "starts_at": ("점검 시작 시각: {value}", "Maintenance start time: {value}"),
    "ends_at": ("점검 종료 예정 시각: {value}", "Scheduled maintenance end time: {value}"),
    "original_estimate_days": ("기존 예상 기간 {value}일", "Original estimate: {value} days"),
    "additional_days": ("기존 예상보다 {value}일 더 걸림", "Takes {value} days longer than the original estimate"),
    "remaining_days": ("오늘부터 완료까지 {value}일 남음", "{value} days remaining from today until completion"),
}


def add_temporal_role_variants(rows):
    variants = []
    for row in rows:
        if not (row["split_group"].startswith("temporal-")
                or row.get("analysis", {}).get("category") == "temporal_role"):
            continue
        request = row["request"]
        language = int(request["output_language"] == "English")
        context = request["context"]
        roles = [TEMPORAL_ROLES[key][language].format(value=value)
                 for key, value in context.items() if key in TEMPORAL_ROLES]
        if roles:
            variants.append(dict(
                row, id=row["id"] + "-role-context", augmentation="temporal_roles",
                request=dict(request, context=dict(context, temporal_roles="; ".join(roles))),
            ))
    rows.extend(variants)


def schema_context_record(example, *, freeze_facts=False):
    descriptions = example.get("field_descriptions") or {
        "Korean": {"subject": "목록에 표시되는 짧은 제목.", "message": "이용자에게 표시되는 안내 본문."},
        "English": {"subject": "Short heading displayed in the list.", "message": "User-facing notice text."},
    }[example["language"]]
    types = {str: "string", int: "integer", bool: "boolean"}
    properties = {}
    for key, value in example["facts"].items():
        properties[key] = {"type": types[type(value)]}
        if freeze_facts:
            properties[key]["const"] = value
    for field in ("subject", "message"):
        properties[field] = {"type": "string", "minLength": 3, "maxLength": 160,
                             "description": descriptions[field]}
    return {"type": "object", "title": example["title"], "description": example["description"],
            "properties": properties, "required": list(properties), "additionalProperties": False}


def template_example(row, facts, reference):
    value = facts[reference]
    literal = re.escape(str(value))
    if type(value) is int:
        literal = rf"(?<!\d){literal}(?!\d)"
    elif re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}", value):
        date_time = datetime.fromisoformat(value)
        hour = date_time.hour % 12 or 12
        period = date_time.hour >= 12
        korean = (f"{date_time.year}년 {date_time.month}월 {date_time.day}일 "
                  f"{'오후' if period else '오전'} {hour}시 {date_time.minute:02d}분")
        day = f"{date_time:%B} {date_time.day}, {date_time.year}"
        clock = f"{hour}:{date_time.minute:02d} {'p.m.' if period else 'a.m.'}"
        literal = "|".join(map(re.escape, (value, korean, f"{day} at {clock}", f"{clock} on {day}")))
    target, count = re.subn(literal, "{{" + reference + "}}", row["target"])
    if count != 1:
        raise ValueError(f"{row['id']}: expected one occurrence of {reference}")
    if row["target"].endswith(".") and not target.endswith("."):
        target += "."
    request = fact_template_request(row["request"], facts)
    _, rendered = render_fact_template(target, request["template_candidates"])
    Draft202012Validator(request["field_schema"]).validate(rendered)
    return dict(row, id=row["id"] + "-template", request=request, target=target,
                expected_reference=reference, augmentation="fact_template")


def add_schema_context_examples(splits, source_path, prefix="schema-context", references=None):
    for dataset in json.loads(source_path.read_text(encoding="utf-8")):
        group = prefix + "-" + dataset["domain"]
        for index, example in enumerate(dataset["examples"], 1):
            language = example["language"]
            schema = schema_context_record(example)
            properties = schema["properties"]
            context = dict(example["facts"])
            record = dict(context, subject=example["subject"], message=example["message"])
            Draft202012Validator(schema).validate(record)
            for field in ("subject", "message"):
                row = make_row(f"{group}-{index}-{field}", group, field, properties[field],
                               dict(context), language, record[field])
                row["request"]["schema_context"] = summarize_schema(schema)
                row["request"]["parent_description"] = schema["description"]
                splits[dataset["split"]].append(row)
                if field == "message" and references and dataset["domain"] in references:
                    reference = references[dataset["domain"]][(index - 1) % 2]
                    splits[dataset["split"]].append(template_example(row, example["facts"], reference))
                context[field] = record[field]


def add_support_speaker_examples(splits, source_path):
    schemas = {
        language: json.loads((DATA_DIR / "test/schemas" / f"support-ticket.{code}.schema.json").read_text(encoding="utf-8"))
        for language, code in (("Korean", "ko"), ("English", "en"))
    }
    for domain in json.loads(source_path.read_text(encoding="utf-8")):
        group = "support-speaker-" + domain["domain"]
        for example in domain["examples"]:
            language = example["language"]
            code = {"Korean": "ko", "English": "en"}[language]
            schema = schemas[language]
            customer = schema["properties"]["message"]["description"]
            agent = {
                "ko": "상담원 답변 본문. 상담원이 고객에게 처리 방법이나 다음 절차를 안내합니다.",
                "en": "Support agent response. Tell the customer how support will handle the issue.",
            }[code]
            for speaker, description in (("customer", customer), ("agent", agent)):
                field = dict(schema["properties"]["message"], description=description)
                context = {"category": domain["category"], "priority": "low", "subject": example["subject"]}
                target = example[speaker]
                row = make_row(f"{group}-{code}-{speaker}", group, "message", field, context, language, target)
                if speaker == "customer":
                    validate_customer_message(target, description)
                    row["request"]["speaker_instruction"] = SPEAKER_INSTRUCTION[code]
                properties = dict(schema["properties"], message=field)
                row["request"]["schema_context"] = summarize_schema(dict(schema, properties=properties))
                row["expected_speaker"] = speaker
                splits[domain["split"]].append(row)


def operational_schema(value):
    if isinstance(value, dict):
        return {"type": "object", "properties": {key: operational_schema(item) for key, item in value.items()}}
    return {"type": {str: "string", int: "integer", float: "number"}[type(value)]}


def add_operational_examples(splits, source_dir):
    for split, group, index, source, facts, examples in operational_records(source_dir):
        for language, title, description, target in examples:
            field = {"type": "string", "description": description, "maxLength": 320}
            schema = operational_schema(facts)
            schema.update(title=title, description=description)
            schema["properties"]["summary"] = field
            Draft202012Validator(schema).validate(dict(facts, summary=target))
            row = make_row(f"{group}-{index}-{language}", group, "summary", field, facts, language, target)
            row["source"] = source
            row["request"].update(parent_description=description, schema_context=summarize_schema(schema))
            splits[split].append(row)


def main():
    examples = json.loads((DATA_DIR / "source/record-examples.json").read_text(encoding="utf-8"))
    splits = {"train": [], "test": []}
    domains = ("support", "support", "software", "review", "notification", "internal-support")
    for index, example in enumerate(examples):
        domain = domains[index // 2]
        split = "test" if domain == "internal-support" else "train"
        for language, records in example["answers"].items():
            for record_index, record in enumerate(records):
                root = example["schema"]
                properties = root["properties"]
                previous = {}
                for name in generation_order(properties):
                    schema = properties[name]
                    if schema.get("type") == "string" and "enum" not in schema and "const" not in schema:
                        row = make_row(f"record-{index}-{language}-{record_index}-{name}", domain, name, schema,
                                       dict(select_context(schema, previous, language)), language, record[name])
                        if summary := summarize_schema(root):
                            row["request"]["schema_context"] = summary
                        if root.get("description"):
                            row["request"]["parent_description"] = root["description"]
                        splits[split].append(row)
                    previous[name] = record[name]

    # These examples exercise the same scalar-to-text format used during inference.
    scalar_cases = [
        ("train", "person", "name", {"type": "string"}, "서지민", "Jamie Brooks"),
        ("train", "person", "age", {"type": "integer", "minimum": 18, "maximum": 90}, "27", "32"),
        ("train", "person", "is_active", {"type": "boolean"}, "true", "false"),
        ("train", "person", "rating", {"type": "number", "minimum": 0, "maximum": 5}, "4.2", "3.5"),
        ("train", "person", "deleted_at", {"type": "null"}, "null", "null"),
        ("train", "tools", "label", {"type": "string", "description": "주방용품 이름 한 단어."}, "주전자", "kettle"),
        ("train", "tools", "label", {"type": "string", "description": "주방용품 검사에서 확인된 결함을 기록한 한 문장."},
         "주전자 손잡이에 금이 가 있습니다.", "The kettle handle is cracked."),
        ("test", "garden", "plant_name", {"type": "string"}, "바질", "basil"),
        ("test", "garden", "pot_count", {"type": "integer", "minimum": 1, "maximum": 10}, "3", "5"),
        ("test", "garden", "needs_water", {"type": "boolean"}, "true", "false"),
        ("test", "garden", "height_cm", {"type": "number", "minimum": 0}, "12.5", "16.2"),
        ("test", "garden", "harvested_at", {"type": "null"}, "null", "null"),
        ("train", "person", "age", {"type": "integer", "minimum": 6, "maximum": 12}, "8", "11"),
        ("train", "person", "age", {"type": "integer", "minimum": 65, "maximum": 80}, "67", "74"),
        ("train", "person", "age", {"type": "integer", "minimum": 18, "maximum": 19}, "18", "19"),
        ("train", "weather", "temperature", {"type": "number", "minimum": -15, "maximum": -2}, "-9.5", "-3"),
        ("train", "weather", "temperature", {"type": "number", "minimum": 24, "maximum": 29}, "24.5", "28"),
        ("train", "weather", "humidity", {"type": "integer", "exclusiveMinimum": 39, "exclusiveMaximum": 44}, "40", "43"),
        ("train", "weather", "rainfall_mm", {"type": "number", "minimum": 0.5, "maximum": 3, "multipleOf": 0.5}, "1.5", "2.5"),
        ("train", "shipping", "parcel_count", {"type": "integer", "minimum": 2}, "3", "6"),
        ("train", "shipping", "parcel_count", {"type": "integer", "maximum": 2}, "1", "2"),
        ("train", "shipping", "weight_kg", {"type": "number", "exclusiveMinimum": 0.5, "exclusiveMaximum": 1.5}, "0.75", "1.25"),
        ("train", "tools", "label", {"type": "string", "minLength": 3, "maxLength": 3, "description": "물건 이름 한 단어."}, "주전자", "cup"),
        ("train", "tools", "label", {"type": "string", "minLength": 5, "maxLength": 10, "description": "Short name for a kitchen item."}, "손잡이컵받침", "tea kettle"),
        ("test", "garden", "pot_count", {"type": "integer", "exclusiveMinimum": 1, "exclusiveMaximum": 4}, "2", "3"),
        ("test", "garden", "pot_count", {"type": "integer", "minimum": 20, "maximum": 24, "multipleOf": 2}, "20", "24"),
        ("test", "garden", "height_cm", {"type": "number", "exclusiveMinimum": 6.5, "maximum": 8}, "7.25", "8"),
        ("test", "garden", "plant_name", {"type": "string", "minLength": 4, "maxLength": 6, "description": "Name of an edible plant."}, "방울토마토", "chives"),
    ]
    for index, (split, group, field, schema, korean, english) in enumerate(scalar_cases):
        for language, target in (("Korean", korean), ("English", english)):
            splits[split].append(make_row(
                f"scalar-{index}-{language}", group, field, schema, {}, language, target
            ))

    source_dir = DATA_DIR / "source"
    e2e_file = source_dir / "e2e-selected.jsonl"
    splits["train"].extend(json.loads(line) for line in e2e_file.read_text(encoding="utf-8").splitlines())
    for case in json.loads((source_dir / "context-examples.json").read_text(encoding="utf-8")):
        schema = json.loads((source_dir / case["schema"]).read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(schema)
        validator = Draft202012Validator(schema)
        for language, records in case["answers"].items():
            for index, record in enumerate(records):
                validator.validate(record)
                group = case["group"]
                splits[case["split"]].extend(
                    context_rows(schema, record, group, language, f"{group}-{language}-{index}")
                )
    for case in json.loads((source_dir / "scenario-examples.json").read_text(encoding="utf-8")):
        for language, variants in case["variants"].items():
            for index, (scenario, title, notice) in enumerate(variants):
                for name, target in (("title", title), ("notice", notice)):
                    description = {
                        "Korean": {"title": "안내 목록에 표시되는 제목.",
                                   "notice": "사용자에게 표시되는 안내 본문. 안내 대상과 관련 수량 또는 시각을 포함합니다."},
                        "English": {"title": "Title displayed in the notice list.",
                                    "notice": "User-facing notice text containing the subject and the applicable quantity or time."},
                    }[language][name]
                    schema = {"type": "string", "minLength": 3, "maxLength": 160, "description": description}
                    group = case["group"]
                    row = make_row(f"{group}-{language}-{index}-{name}", group, name, schema, {}, language, target)
                    row["request"]["scenario"] = scenario
                    splits[case["split"]].append(row)
    for dataset in json.loads((source_dir / "temporal-examples.json").read_text(encoding="utf-8")):
        group = dataset["group"]
        field = dataset["field"]
        for index, example in enumerate(dataset["examples"]):
            for language in ("Korean", "English"):
                answer = example[language]
                schema = {
                    "type": "string", "minLength": 3, "maxLength": 160,
                    "description": answer["description"],
                }
                Draft202012Validator(schema).validate(answer["target"])
                splits[dataset["split"]].append(make_row(
                    f"{group}-{language}-{index}", group, field, schema,
                    example["context"], language, answer["target"],
                ))
    add_category_examples(splits, source_dir / "category-examples.json")
    add_temporal_role_variants(splits["train"])
    add_schema_context_examples(splits, source_dir / "schema-context-examples.json")
    references = json.loads((source_dir / "fact-template-references.json").read_text(encoding="utf-8"))
    for filename, prefix in (("record-role-contrasts", "record-role"),
                             ("fact-grounding-examples", "fact-grounding"),
                             ("fact-grounding-holdout", "fact-grounding")):
        add_schema_context_examples(splits, source_dir / (filename + ".json"), prefix, references)
    add_support_speaker_examples(splits, source_dir / "support-speaker-pairs.json")
    add_operational_examples(splits, source_dir)
    for split, rows in splits.items():
        folder = DATA_DIR / split
        folder.mkdir(exist_ok=True)
        (folder / "values.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
        )
    manifest = {
        "sources": ["Project-authored examples", "Cleaned E2E NLG, CC-BY-SA-4.0", NYC_SOURCE, USGS_SOURCE],
        "split_rule": "Domains grouped together; translated description variants share a split",
        "splits": {
            split: {
                "count": len(rows),
                "augmentations": dict(sorted(Counter(
                    row["augmentation"] for row in rows if "augmentation" in row
                ).items())),
                "groups": sorted({row["split_group"] for row in rows}),
                "categories": dict(sorted(Counter(
                    row["analysis"]["category"] for row in rows if "analysis" in row
                ).items())),
            }
            for split, rows in splits.items()
        },
    }
    (DATA_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False))


if __name__ == "__main__":
    main()
