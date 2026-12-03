"""Prepare a bilingual grouped-ticket pilot using existing annotated records."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def grouped_request(schema, context, language):
    fields = {key: schema["properties"][key] for key in ("subject", "message")}
    return {"task": "support_ticket_pair", "fields": fields, "context": context, "output_language": language,
            "target_type": "object", "field_schema": {"type": "object", "properties": fields,
                                                      "required": list(fields), "additionalProperties": False}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--extra-source", type=Path, help="Additional annotated customer tickets")
    args = parser.parse_args()
    source = json.loads((ROOT / "source/support-speaker-pairs.json").read_text(encoding="utf-8"))
    if args.extra_source:
        source.extend(json.loads(args.extra_source.read_text(encoding="utf-8")))
    schemas = {lang: json.loads((ROOT / f"test/schemas/support-ticket.{code}.schema.json").read_text(encoding="utf-8"))
               for lang, code in (("Korean", "ko"), ("English", "en"))}
    args.out.mkdir(parents=True, exist_ok=False)
    for split in ("train", "test"):
        rows = []
        for case in source:
            if case["split"] != split:
                continue
            for example in case["examples"]:
                language = example["language"]
                priorities = ((case["priority"],) if "priority" in case else
                              ("low", "normal", "high") if split == "train" else ("normal",))
                for priority in priorities:
                    context = {"category": case["category"], "priority": priority}
                    request = grouped_request(schemas[language], context, language)
                    rows.append({"id": f"{case['domain']}-{language}-{priority}", "split_group": case["domain"],
                                 "request": request, "target": {"subject": example["subject"], "message": example["customer"]}})
        path = args.out / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        print(split, len(rows))


if __name__ == "__main__":
    main()
