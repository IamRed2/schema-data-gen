"""Experimental single-fact sentence templates for date and duration fields."""

import re


FACT_TEMPLATE_TASK = "fact_template"
TEMPLATE_INSTRUCTIONS = """Write a natural sentence for the requested field as a JSON string.
Choose exactly one key from template_candidates based on the field and schema descriptions.
Use {{key}} exactly once in place of the chosen date, time or duration.
Keep the relevant subject or item name in the sentence. Do not write any literal digits.
Add the duration unit after the placeholder when needed.
Return only the JSON string containing the template in the requested language.
"""
PLACEHOLDER = re.compile(r"\{\{([a-zA-Z_][a-zA-Z_0-9]*)\}\}")
KEY = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")
DURATION_KEY = re.compile(r"(?:days?|hours?|minutes?|seconds?|duration)(?:_|$)", re.IGNORECASE)
TIME_VALUE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:$|[ T])|^\d{1,2}:\d{2}|"
                        r"^(?:오전|오후)\s*\d|^\d{1,2}\s*[ap]\.m\.", re.IGNORECASE)
TEMPORAL_FIELD = re.compile(r"기간|일수|소요|시각|시간|날짜|마감|개시|시작일|종료일|더 걸|"
                            r"duration|deadline|cutoff|\b(?:date|time|days|hours|minutes)\b", re.IGNORECASE)
HEADING = re.compile(r"제목|\b(?:heading|title)\b", re.IGNORECASE)
DEADLINE = re.compile(r"마감|최종 접수|마지막 시각|deadline|cutoff", re.IGNORECASE)
TOTAL_DURATION = re.compile(r"(?:총|전체).{0,12}(?:기간|일수)|(?:total|revised).{0,12}duration", re.IGNORECASE)


def fact_template_request(request, facts):
    candidates = {
        key: value for key, value in facts.items()
        if type(value) is int or isinstance(value, str) and re.search(r"\d", value)
    }
    return dict(request, task=FACT_TEMPLATE_TASK, template_candidates=candidates)


def prepare_fact_template(request, context):
    schema = request["field_schema"]
    description = schema.get("description", "")
    if (request["target_type"] != "string" or "format" in schema or "pattern" in schema
            or not TEMPORAL_FIELD.search(description) or HEADING.search(description)):
        return request
    candidates = {
        key: value for key, value in context.items()
        if KEY.fullmatch(key) and (
            type(value) is int and DURATION_KEY.search(key)
            or isinstance(value, str) and TIME_VALUE.search(value)
        )
    }
    if not candidates:
        return request
    return fact_template_request(dict(request, context=context), candidates)


def field_instructions(request, default):
    return TEMPLATE_INSTRUCTIONS if request.get("task") == FACT_TEMPLATE_TASK else default


def known_fact_sentence(request):
    """Render explicitly identifiable single facts without calling a language model."""
    description = request["field_schema"]["description"]
    item = request["context"].get("item")
    if not isinstance(item, str) or not item.strip():
        return None
    candidates = request["template_candidates"]
    english = request["output_language"] == "English"
    if (DEADLINE.search(description) and not TOTAL_DURATION.search(description)
            and not re.search(r"시작|개시|\b(?:starts?|begins?|versus)\b", description, re.IGNORECASE)):
        matches = [value for key, value in candidates.items()
                   if isinstance(value, str) and DEADLINE.search(key)]
        if len(matches) == 1 and re.search(r"업로드|upload", description, re.IGNORECASE):
            value, = matches
            return (f"The upload deadline for {item} is {value}." if english
                    else f"{item} 업로드 마감은 {value}입니다.")
    if (TOTAL_DURATION.search(description) and not DEADLINE.search(description)
            and re.search(r"기간만|일수만|\bonly\b", description, re.IGNORECASE)
            and not re.search(r"검수|비교|기존 예상|inspection|quality check|original estimate|versus",
                              description, re.IGNORECASE)):
        matches = [value for key, value in candidates.items()
                   if type(value) is int and re.search(r"(?:total|revised)_days$", key, re.IGNORECASE)]
        if len(matches) == 1:
            value, = matches
            if english:
                return f"The revised duration for {item} is {value} {'day' if value == 1 else 'days'}."
            return f"{item}의 변경 후 전체 작업 기간은 {value}일입니다."
    return None


def render_fact_template(template, candidates):
    matches = list(PLACEHOLDER.finditer(template))
    if len(matches) != 1:
        raise ValueError("Expected exactly one fact placeholder.")
    match = matches[0]
    key = match[1]
    literal = template[:match.start()] + template[match.end():]
    if key not in candidates or re.search(r"[{}\d]", literal):
        raise ValueError("Template contains an unknown fact, an extra brace or a literal number.")
    suffix = template[match.end():]
    value = str(candidates[key])
    if value.endswith(".") and suffix.startswith("."):
        value = value[:-1]
    return key, template[:match.start()] + value + suffix
