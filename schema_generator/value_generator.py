import json
import math
import random
import re
import subprocess
import unicodedata
from datetime import date, datetime, time, timedelta, timezone
from fractions import Fraction
from uuid import UUID

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError
from jsonschema.validators import extend

from schema_generator.context_selection import select_context
from schema_generator.common_fields import sample_common_string
from schema_generator.field_order import generation_order
from schema_generator.speaker import (
    AGENT_REPLY, CUSTOMER_MESSAGE, SPEAKER_INSTRUCTION, validate_customer_message, validate_support_topic,
)
from schema_generator.fact_templates import (
    FACT_TEMPLATE_TASK, field_instructions, known_fact_sentence, prepare_fact_template, render_fact_template,
)
from schema_generator.schema_context import summarize_schema


INSTRUCTIONS = """Generate one fictional field value as a JSON string.
Read the field name, description, type, constraints and related values together.
When a scenario is provided, read it in full and use the facts relevant to the field.
Descriptions are optional. Infer familiar fields such as name and age from names.
Use the requested language for natural language values.
For integer/number return numeric text, for boolean return "true" or "false",
and for null return "null", all encoded as a JSON string.
Return only the JSON string containing the actual value.
"""
TYPES = {"object", "array", "string", "integer", "number", "boolean", "null"}
UNSUPPORTED = {
    "$ref", "$dynamicRef", "allOf", "anyOf", "oneOf", "not", "if", "then", "else",
    "dependentSchemas", "dependentRequired", "patternProperties", "contains",
    "unevaluatedProperties", "unevaluatedItems",
}


def validate_decimal_multiple(validator, divisor, value, schema):
    if validator.is_type(value, "number"):
        ratio = Fraction(str(value)) / Fraction(str(divisor))
        if ratio.denominator != 1:
            yield ValidationError(f"{value!r} is not a multiple of {divisor}")


# JSON decimal literals can give a near-integer quotient in binary floating point.
GenerationValidator = extend(Draft202012Validator, {"multipleOf": validate_decimal_multiple})


def check_supported(schema, path="$"):
    if schema is False:
        raise ValueError(f"{path}: a false schema cannot generate a value.")
    if schema is True:
        return
    unsupported = UNSUPPORTED.intersection(schema)
    if unsupported:
        raise ValueError(f"{path}: generation does not yet support {', '.join(sorted(unsupported))}.")
    kinds = schema.get("type", [])
    if isinstance(kinds, str):
        kinds = [kinds]
    if set(kinds) - TYPES:
        raise ValueError(f"{path}: unsupported type.")
    properties = schema.get("properties", {})
    for name in schema.get("required", []):
        if name in properties:
            check_supported(properties[name], f"{path}.{name}")
    prefix = schema.get("prefixItems", [])
    maximum_items = schema.get("maxItems")
    reaches_items = maximum_items is None or maximum_items > len(prefix)
    for index, child in enumerate(prefix[:maximum_items]):
        if child is False:
            reaches_items = False
            break
        check_supported(child, f"{path}[{index}]")
    if reaches_items and "items" in schema and schema["items"] is not False:
        check_supported(schema["items"], f"{path}[]")
    if isinstance(schema.get("additionalProperties"), dict):
        check_supported(schema["additionalProperties"], path + ".*")


def parse_value(text, kind):
    if kind == "string":
        return text
    value = json.loads(text.strip())
    json.dumps(value, allow_nan=False)
    if kind == "integer":
        valid = type(value) is int
    elif kind == "number":
        valid = type(value) in (int, float)
    elif kind == "boolean":
        valid = type(value) is bool
    else:
        valid = value is None
    if not valid:
        raise ValueError(f"Expected text representing {kind}.")
    return value


def sample_bounded_number(validator, kind, sampler):
    schema = validator.schema
    lower = schema.get("minimum")
    upper = schema.get("maximum")
    exclusive_lower = schema.get("exclusiveMinimum")
    exclusive_upper = schema.get("exclusiveMaximum")
    if exclusive_lower is not None and (lower is None or exclusive_lower >= lower):
        lower = exclusive_lower
    else:
        exclusive_lower = None
    if exclusive_upper is not None and (upper is None or exclusive_upper <= upper):
        upper = exclusive_upper
    else:
        exclusive_upper = None
    multiple = schema.get("multipleOf")
    if lower is not None and upper is not None and (
        lower > upper or (lower == upper and (exclusive_lower is not None or exclusive_upper is not None))
    ):
        raise ValueError("Numeric bounds cannot be satisfied.")
    if lower is None and upper is None and multiple is None:
        return None
    step = Fraction(str(multiple)) if multiple is not None else Fraction(1)
    if kind == "integer":
        step = Fraction(step.numerator)
    if kind == "integer" or multiple is not None:
        first = None if lower is None else math.ceil(Fraction(str(lower)) / step)
        last = None if upper is None else math.floor(Fraction(str(upper)) / step)
        if first is not None and exclusive_lower is not None and first * step == Fraction(str(lower)):
            first += 1
        if last is not None and exclusive_upper is not None and last * step == Fraction(str(upper)):
            last -= 1
        if first is None and last is None:
            first, last = 0, 100
        if first is None:
            first = max(0, last - 100) if last > 0 else last - 100
        last = first + 100 if last is None else last
        if first <= last:
            for _ in range(16):
                number = sampler.randint(first, last) * step
                value = int(number) if number.denominator == 1 else float(number)
                if validator.is_valid(value):
                    return value
        else:
            raise ValueError("Numeric bounds contain no allowed multiple.")
    else:
        first = math.nextafter(lower, math.inf) if exclusive_lower is not None else lower
        last = math.nextafter(upper, -math.inf) if exclusive_upper is not None else upper
        if first is None:
            first = max(0, last - 100) if last > 0 else last - 100
        last = first + 100 if last is None else last
        if first <= last:
            ratio = sampler.random()
            sampled = first * (1 - ratio) + last * ratio
            rounded = round(sampled, 2)
            for value in (rounded, sampled, first, last):
                if math.isfinite(value) and validator.is_valid(value):
                    return value
    return None


def sample_formatted_string(validator, name, context, reference_date, sampler):
    format_name = validator.schema.get("format")
    if format_name not in {"email", "idn-email", "uuid", "date", "date-time", "time"}:
        return None

    field = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()
    if format_name in {"date", "date-time"}:
        first = max(date.min.toordinal(), reference_date.toordinal() - 365)
        last = reference_date.toordinal()
        if field in {"expires_at", "expiry_date", "expiration_date", "만료일", "만료일시"}:
            first, last = last, min(date.max.toordinal(), last + 365)
        if field in {"birth_date", "birthdate", "date_of_birth", "dob", "생년월일"}:
            age = next((context[key] for key in ("age", "나이") if key in context), None)
            if type(age) is int and 0 <= age < reference_date.year:
                year = reference_date.year - age
                first = date(max(1, year - 1), 1, 1).toordinal()
                last = min(date(year, 12, 31), reference_date).toordinal()
            else:
                age = None
                first = max(date.min.toordinal(), last - 80 * 366)
                last = max(first, last - 18 * 365)
        else:
            age = None

    if format_name in {"email", "idn-email"}:
        display_name = context.get("name", context.get("full_name", ""))
        ascii_name = unicodedata.normalize("NFKD", display_name if isinstance(display_name, str) else "")
        stem = ".".join(re.findall(r"[a-z0-9]+", ascii_name.lower()))[:40].strip(".") or "user"
        suffix = str(sampler.randint(1000, 999999))
        maximum = min(64, validator.schema.get("maxLength", 76) - len("@example.com"))
        minimum = max(1, validator.schema.get("minLength", 1) - len("@example.com"))
        if maximum < minimum:
            return None
        local = (stem[:max(0, maximum - len(suffix))] + suffix)[-maximum:]
        candidate = local.ljust(minimum, "0") + "@example.com"
        return candidate if validator.is_valid(candidate) else None

    for _ in range(24):
        if format_name == "uuid":
            candidate = str(UUID(int=sampler.getrandbits(128), version=4))
        else:
            if format_name != "time":
                day = date.fromordinal(sampler.randint(first, last))
                if age is not None:
                    elapsed = reference_date.year - day.year - (
                        (reference_date.month, reference_date.day) < (day.month, day.day)
                    )
                    if elapsed != age:
                        continue
            if format_name == "date":
                candidate = day.isoformat()
            else:
                clock = time(sampler.randrange(24), sampler.randrange(60), sampler.randrange(60), tzinfo=timezone.utc)
                stamp = clock if format_name == "time" else datetime.combine(day, clock)
                candidate = stamp.isoformat(timespec="seconds").replace("+00:00", "Z")
        if validator.is_valid(candidate):
            return candidate
    return None


def value_output_schema(request):
    output_schema = {"type": "string"}
    if request.get("task") == FACT_TEMPLATE_TASK:
        keys = "|".join(re.escape(key) for key in request["template_candidates"])
        text = r'[^{}0-9"\\\u0000-\u001f]{0,160}'
        output_schema["pattern"] = "^" + text + r"\{\{(" + keys + r")\}\}" + text + "$"
        return output_schema
    patterns = {
        "integer": "^-?(0|[1-9][0-9]*)$",
        "number": "^-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+-]?[0-9]+)?$",
        "boolean": "^(true|false)$",
        "null": "^null$",
    }
    if request["target_type"] in patterns:
        output_schema["pattern"] = patterns[request["target_type"]]
    field_schema = request["field_schema"]
    if request["target_type"] == "string" and "pattern" not in field_schema:
        for keyword in ("minLength", "maxLength"):
            if keyword in field_schema:
                output_schema[keyword] = field_schema[keyword]
    if request["target_type"] == "integer" and "minimum" in field_schema and "maximum" in field_schema:
        lower, upper = math.ceil(field_schema["minimum"]), math.floor(field_schema["maximum"])
        if upper - lower <= 1000:
            validator = Draft202012Validator(field_schema)
            allowed = [str(value) for value in range(lower, upper + 1) if validator.is_valid(value)]
            if not allowed:
                raise ValueError("No integer satisfies the field constraints.")
            output_schema = {"type": "string", "enum": allowed}
    return output_schema


def request_value(runner, model, adapter, seed, request):
    output_schema = value_output_schema(request)
    command = [
        str(runner), "-m", str(model), "--conversation", "--single-turn",
        "--no-display-prompt", "--color", "off", "--no-warmup", "--no-escape",
        "--ctx-size", "4096", "--predict", "512",
        "--system-prompt", field_instructions(request, INSTRUCTIONS),
        "--prompt", json.dumps(request, ensure_ascii=False) + "\n/no_think",
        "--json-schema", json.dumps(output_schema),
        "--seed", str(seed),
    ]
    if adapter is not None:
        command.extend(["--lora", str(adapter)])
    result = subprocess.run(
        command, stdin=subprocess.DEVNULL, capture_output=True,
        encoding="utf-8", errors="replace", cwd=runner.parent,
    )
    if result.returncode:
        raise RuntimeError(f"llama-completion exited with code {result.returncode}: {result.stderr.strip()}")
    return decode_value(result.stdout)


def decode_value(output):
    value, _ = json.JSONDecoder().raw_decode(output.lstrip())
    if not isinstance(value, str):
        raise ValueError("The model must return a string containing the field value.")
    return value


def generate_values(validator, count, language, runner, model, adapter=None, seed=None, backend=None,
                    scenario=None, reference_date=None, fact_templates=False, stream=False, shared_facts=False):
    if shared_facts and backend is None:
        raise ValueError("Shared facts require a backend that accepts an output schema.")
    check_supported(validator.schema)
    sampler = random.Random(seed)
    reference_date = reference_date if reference_date is not None else date.today()
    schema_context = summarize_schema(validator.schema)

    def unused_choices(child, used):
        spec = child.schema
        if spec is False:
            return []
        if spec is True:
            return None
        if "const" in spec:
            candidates = [spec["const"]]
        elif "enum" in spec:
            candidates = spec["enum"]
        elif spec.get("type") == "boolean":
            candidates = [False, True]
        elif spec.get("type") == "null":
            candidates = [None]
        else:
            return None
        choices = []
        for value in candidates:
            if child.is_valid(value) and not any(
                child.evolve(schema={"const": value}).is_valid(other) for other in (*used, *choices)
            ):
                choices.append(value)
        return choices

    def build(current, name, path, context, depth=0, parent_description=None, siblings=None):
        if depth > 32:
            raise ValueError(f"{path}: maximum generation depth exceeded.")
        schema = current.schema
        if schema is False:
            raise ValueError(f"{path}: a false schema cannot generate a value.")
        if schema is True:
            schema = {}
        if "const" in schema:
            current.validate(schema["const"])
            return schema["const"]
        if "enum" in schema:
            choices = [value for value in schema["enum"] if current.is_valid(value)]
            if not choices:
                raise ValueError(f"{path}: no enum value satisfies the schema.")
            return sampler.choice(choices)
        kind = schema.get("type")
        if kind is None:
            kind = "object" if "properties" in schema else "array" if "items" in schema or "prefixItems" in schema else "string"
        if isinstance(kind, list):
            first = sampler.choice(kind)
            for alternative in (first, *(item for item in kind if item != first)):
                branch = current.evolve(schema={**schema, "type": alternative})
                try:
                    value = build(branch, name, path, context, depth, parent_description, siblings)
                    branch.validate(value)
                    return value
                except (ValueError, ValidationError, RuntimeError) as error:
                    failure = error
            raise ValueError(f"{path}: no type alternative could be generated: {failure}") from failure
        if kind == "object":
            result = {}
            properties = schema.get("properties", {})
            required = set(schema.get("required", []))
            name_validator = current.evolve(schema=schema.get("propertyNames", True))
            forbidden = sorted(key for key in required if not name_validator.is_valid(key))
            if forbidden:
                raise ValueError(f"{path}: required property {forbidden[0]!r} violates propertyNames.")
            properties = {key: spec for key, spec in properties.items() if name_validator.is_valid(key)}
            additional = schema.get("additionalProperties", {})
            minimum_properties = schema.get("minProperties", 0)
            maximum_properties = schema.get("maxProperties")
            if maximum_properties is not None and minimum_properties > maximum_properties:
                raise ValueError(f"{path}: minProperties is greater than maxProperties.")
            if maximum_properties is not None and len(required) > maximum_properties:
                raise ValueError(f"{path}: maxProperties is smaller than the required property count.")
            extra_names = required - properties.keys()
            output_order = [*properties, *sorted(extra_names)]
            children = [*generation_order(properties), *sorted(extra_names)]
            text_fields = {
                key: spec for key, spec in properties.items()
                if isinstance(spec, dict) and spec.get("type") == "string" and spec.get("description")
                and not spec.keys() & {"const", "enum", "format", "pattern", "x-context-fields"}
            } if shared_facts and (maximum_properties is None or len(children) <= maximum_properties) else {}
            if len(text_fields) >= 2:
                fixed_fields = [
                    key for key in children if isinstance(spec := properties.get(key), dict)
                    and (spec.get("type") in ("boolean", "null")
                         or (spec.get("type") in ("integer", "number") and spec.keys() &
                             {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"})
                         or any(flag in spec for flag in ("const", "enum")))
                ]
                children = fixed_fields + [key for key in children if key not in fixed_fields]
            for child_name in children:
                if child_name in result:
                    continue
                optional = child_name not in required
                if optional and maximum_properties is not None:
                    if len(result.keys() | required) >= maximum_properties:
                        continue
                if child_name in text_fields and len(text_fields) >= 2:
                    known = {key: value for key, value in (context | result).items()
                             if isinstance(value, (str, int, float, bool)) or value is None}
                    if known or scenario:
                        result.update(group_text(current, text_fields, known, path, schema.get("description")))
                        text_fields = {}
                        if child_name in result:
                            continue
                child_schema = properties.get(child_name, additional)
                child = current.evolve(schema=child_schema)
                child_path = f"{path}.{child_name}"
                try:
                    if optional:
                        check_supported(child_schema, child_path)
                    value = build(child, child_name, child_path, context | result,
                                  depth + 1, schema.get("description"), properties)
                    child.validate(value)
                except (ValueError, ValidationError, RuntimeError):
                    if not optional:
                        raise
                else:
                    result[child_name] = value
            ordered = {key: result[key] for key in output_order if key in result}
            if len(ordered) < minimum_properties and additional is not False:
                child = current.evolve(schema=additional)
                check_supported(additional, path + ".*")
                names = unused_choices(name_validator, ())
                if names is None:
                    digits = str.maketrans("0123456789", "abcdefghij")
                    names = (candidate for index in range(minimum_properties + len(properties) + 16)
                             for candidate in (f"field{index}", "field" + str(index).translate(digits)))
                for key in names:
                    if len(ordered) >= minimum_properties:
                        break
                    if (not isinstance(key, str) or key in schema.get("properties", {})
                            or key in ordered or not name_validator.is_valid(key)):
                        continue
                    if child.is_valid(None):
                        ordered[key] = None
                    else:
                        ordered[key] = build(child, key, f"{path}.{key}", context | ordered, depth + 1,
                                             schema.get("description"), properties)
            current.validate(ordered)
            return ordered
        if kind == "array":
            minimum = schema.get("minItems", 0)
            prefix = schema.get("prefixItems", [])
            default_maximum = max(minimum, len(prefix), 3)
            maximum = schema.get("maxItems", default_maximum)
            first_forbidden = next((index for index, item in enumerate(prefix) if item is False), len(prefix))
            if first_forbidden < len(prefix):
                maximum = min(maximum, first_forbidden)
            if schema.get("items") is False:
                maximum = min(maximum, len(prefix))
            item_schema = schema.get("items")
            if schema.get("uniqueItems") and not prefix and isinstance(item_schema, dict):
                available = unused_choices(current.evolve(schema=item_schema), ())
                if available is not None:
                    maximum = min(maximum, len(available))
            if maximum < minimum:
                raise ValueError(f"{path}: array bounds cannot be satisfied.")
            length = sampler.randint(minimum, min(maximum, max(minimum, len(prefix), 3)))
            result = []
            for index in range(length):
                child_schema = prefix[index] if index < len(prefix) else schema.get("items", {})
                child = current.evolve(schema=child_schema)
                if schema.get("uniqueItems"):
                    remaining = unused_choices(child, result)
                    if remaining is not None:
                        if remaining:
                            result.append(sampler.choice(remaining))
                            continue
                        if index >= minimum:
                            break
                        raise ValueError(f"{path}: no unused value satisfies the array item schema.")
                for attempt in range(3):
                    value = build(
                        child, name, f"{path}[{index}]", context, depth + 1, schema.get("description")
                    )
                    if not schema.get("uniqueItems") or all(
                        not current.evolve(schema={"const": item}).is_valid(value) for item in result
                    ):
                        break
                else:
                    if index >= minimum:
                        break
                    raise ValueError(f"{path}: could not generate unique array items.")
                result.append(value)
            current.validate(result)
            return result

        if kind == "string":
            maximum_length = schema.get("maxLength")
            if maximum_length is not None and schema.get("minLength", 0) > maximum_length:
                raise ValueError(f"{path}: minLength is greater than maxLength.")
            if maximum_length == 0:
                current.validate("")
                return ""
            candidate = sample_formatted_string(current, name, context, reference_date, sampler)
            if candidate is not None:
                return candidate
            if siblings is not None and scenario is None:
                candidate = sample_common_string(current, name, siblings, context, language, sampler)
                if candidate is not None:
                    return candidate
        elif kind in ("integer", "number"):
            candidate = sample_bounded_number(current, kind, sampler)
            if candidate is not None:
                return candidate
        elif kind in ("boolean", "null"):
            return bool(sampler.getrandbits(1)) if kind == "boolean" else None

        request = {
            "field_name": name, "path": path, "field_schema": schema,
            "target_type": kind, "context": select_context(schema, context, language) if kind == "string" else context,
            "output_language": {"ko": "Korean", "en": "English"}[language],
        }
        if parent_description:
            request["parent_description"] = parent_description
        if schema_context:
            request["schema_context"] = schema_context
        if scenario:
            request["scenario"] = scenario
        description = schema.get("description", "")
        customer_message = kind == "string" and CUSTOMER_MESSAGE.search(description)
        if customer_message:
            request["speaker_instruction"] = SPEAKER_INSTRUCTION[language]
        elif kind == "string" and AGENT_REPLY.search(description):
            request["speaker_instruction"] = (
                "상담원으로서 고객에게 직접 답하고, 확인한 내용과 다음 조치를 설명하세요." if language == "ko" else
                "Address the customer directly. Say what I or we checked, then give a concrete next step."
            )
        if fact_templates:
            request = prepare_fact_template(request, context)
        if request.get("task") == FACT_TEMPLATE_TASK:
            sentence = known_fact_sentence(request)
            if sentence is not None and current.is_valid(sentence):
                # Keep later fields aligned with the seeded single-attempt model path.
                sampler.randrange(2**32 - 1)
                return sentence
        for attempt in range(3):
            try:
                attempt_seed = sampler.randrange(2**32 - 1)
                text = (
                    request_value(runner, model, adapter, attempt_seed, request)
                    if backend is None else backend(request, attempt_seed)
                )
                if request.get("task") == FACT_TEMPLATE_TASK:
                    _, text = render_fact_template(text, request["template_candidates"])
                value = parse_value(text, kind)
                current.validate(value)
                if customer_message:
                    validate_customer_message(value, description)
                if kind == "string":
                    validate_support_topic(value, description, context, language)
                return value
            except (ValueError, ValidationError) as error:
                failure = error.message if isinstance(error, ValidationError) else str(error)
                request["previous_validation_error"] = failure
        raise RuntimeError(f"{path}: value generation failed after 3 attempts: {failure}")

    def group_text(current, fields, known, path, description):
        output = {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}
        request = {"task": "shared_text_fields", "path": path, "fields": fields, "context": known,
                   "output_language": {"ko": "Korean", "en": "English"}[language]}
        if scenario:
            request["scenario"] = scenario
        if description:
            request["parent_description"] = description
        if schema_context:
            request["schema_context"] = schema_context
        for _ in range(2):
            try:
                values = backend(request, sampler.randrange(2**32 - 1), output_schema=output)
                current.evolve(schema=output).validate(values)
                for key, spec in fields.items():
                    field_description = spec["description"]
                    value = values[key]
                    limit = spec.get("maxLength")
                    if limit is not None and limit >= 80 and len(value) >= limit - 3:
                        if not value.rstrip().endswith((".", "!", "?", "。", "！", "？")):
                            raise ValueError(f"{key}: finish the text in a complete sentence before the length limit.")
                    if CUSTOMER_MESSAGE.search(field_description):
                        validate_customer_message(value, field_description)
                    validate_support_topic(value, field_description, known | values, language)
                return values
            except (ValueError, ValidationError, RuntimeError) as error:
                request["previous_validation_error"] = error.message if isinstance(error, ValidationError) else str(error)
        return {}

    def records():
        for _ in range(count):
            record = build(validator, "value", "$", {})
            validator.validate(record)
            yield record

    return records() if stream else list(records())
