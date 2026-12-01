"""Select one temporal fact when a field clearly requests its role."""

import re


TEMPORAL_CONTEXT = (
    {
        "original_estimate_days": ("기존 예상 기간", "original estimated duration",
                                   r"(?:기존|최초|처음).{0,12}예상|original (?:estimat\w*|duration)"),
        "additional_days": ("기존 예상 대비 추가 소요 기간", "extra duration beyond the original estimate",
                            r"추가.{0,8}(?:기간|소요|일수)|더 걸|(?:extra|additional) (?:duration|time|days)|days longer"),
        "total_days": ("변경 후 전체 소요 기간", "revised total duration",
                       r"(?:총|전체)\s*(?:소요|기간|일수)|total (?:duration|time|days)"),
        "remaining_days": ("오늘부터 완료까지 남은 기간", "duration remaining until completion",
                           r"남은.{0,7}(?:기간|일수)|(?:days|duration|time) remaining|remaining (?:days|duration|time)"),
    },
    {
        "opens_on": ("접수 시작일", "opening date",
                     r"시작일|개시일|개막일|opening date"),
        "closes_on": ("제출 마감일", "submission deadline",
                      r"마감일|종료일|폐막일|submission deadline|closing date"),
        "applications_close_on": ("신청서 제출 마감일", "application submission deadline",
                                   r"제출 마감일|신청 마감일|submission deadline"),
        "results_on": ("심사 결과 발표일", "results announcement date",
                       r"결과 발표일|발표 날짜|(?:result\w*.*announc|announc\w*.*result)"),
    },
)


def select_context(schema, context, language):
    """Keep the existing context if no single competing temporal role is clear."""
    explicit = schema.get("x-context-fields")
    language_index = int(language in {"en", "English"})
    if explicit is not None:
        if (not isinstance(explicit, list) or not explicit
                or any(not isinstance(key, str) or key not in context for key in explicit)):
            return context
        selected = {key: context[key] for key in explicit}
        if len(selected) == 1:
            key = next(iter(selected))
            for roles in TEMPORAL_CONTEXT:
                if key in roles:
                    selected["selected_duration_role"] = roles[key][language_index]
                    break
        return selected

    description = schema.get("description")
    if not isinstance(description, str):
        return context
    for roles in TEMPORAL_CONTEXT:
        candidates = roles.keys() & context.keys()
        if len(candidates) < 2:
            continue
        matches = [key for key in candidates if re.search(roles[key][2], description, re.IGNORECASE)]
        if set(matches) == {"original_estimate_days", "additional_days"} and re.search(
            r"(?:기존|최초|처음).{0,12}예상\s*(?:대비|보다)|beyond the original estimate",
            description, re.IGNORECASE,
        ) and not re.search(r"\band\b|\bversus\b|및|그리고|비교", description, re.IGNORECASE):
            matches = ["additional_days"]
        if len(matches) == 1:
            selected = {key: value for key, value in context.items() if key not in candidates or key == matches[0]}
            selected["selected_duration_role"] = roles[matches[0]][language_index]
            return selected
    return context
