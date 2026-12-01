"""Small local providers for familiar mock fields and explicit fact coverage."""

import re


PEOPLE = {
    "ko": (
        "김 이 박 최 정 윤 강 조 장 임 한 오 서 신 권 황 안 송 전 홍".split(),
        "서윤 민준 지안 도현 수아 하준 유진 지호 예린 서준 지우 시우 "
        "채원 현우 민서 건우 소윤 주원 다은 은우 예원 태윤 나은 지훈".split(),
    ),
    "en": (
        "Avery Jordan Morgan Riley Casey Taylor Emma Logan Maya Ethan "
        "Nora Liam Sofia Noah Chloe Owen Leah Miles Imani Lucas".split(),
        "Brooks Reed Bennett Park Rivera Hayes Morgan Lee Ellis Martinez "
        "Foster Chen Green Patel James Carter Bell Ross Kim Nguyen".split(),
    ),
}
PERSON_NAMES = {
    language: tuple(("" if language == "ko" else " ").join((a, b)) for a in first for b in last)
    for language, (first, last) in PEOPLE.items()
}
STREETS = {
    "ko": ("한빛로", "솔마루길", "푸른숲로", "늘봄길", "다온로", "샘터길", "해솔로", "은하길"),
    "en": ("Willow Lane", "Birch Avenue", "Cedar Street", "Maple Court", "Juniper Drive",
           "Elm Street", "Meadow Road", "Fern Lane"),
}
CITIES = {"ko": ("수원시", "전주시", "춘천시", "성남시"), "en": ("Madison", "Portland", "Raleigh", "Denver")}
EVENTS = {
    "ko": {"workshop": ("생활 공예 체험", "수채화 실습"), "seminar": ("지역 문화 세미나", "디자인 세미나"),
           "tour": ("도시 건축 탐방", "지역 역사 해설 투어")},
    "en": {"workshop": ("Watercolor Workshop", "Craft Workshop"), "seminar": ("Local History Seminar",),
           "tour": ("Architecture Walking Tour", "Neighborhood History Tour")},
}
VENUES = {"ko": ("한빛문화센터", "솔마루시민회관", "푸른숲교육관"),
          "en": ("Cedar Community Center", "Willow Hall", "Birch Learning Center")}
EVENT_NOTICE_FIELDS = ("event_name", "location", "capacity")
RATE_LIMIT_FIELDS = ("status_code", "retry_after_seconds")


def describes_event_notice(description):
    return (all(word in description for word in ("행사명", "장소", "최대 참가"))
            or all(word in description for word in ("event name", "venue", "maximum capacity")))


def describes_rate_limit(description):
    return (all(term in description for term in ("rate limit", "retry interval"))
            or "재시도" in description and re.search(r"요청\s*(?:한도|제한)", description))


def sample_common_string(validator, name, siblings, context, language, sampler):
    schema = validator.schema
    if "format" in schema:
        return None
    description = schema.get("description", "").casefold()
    name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).casefold()
    event_type = context.get("event_type")
    if name in {"name", "full_name", "이름", "성명"} and (
        re.search(r"성명|사람 이름|고객 이름|person.?s name|full name", description)
        or not description and siblings.keys() & {"age", "email", "birth_date", "나이"}
    ):
        candidates = PERSON_NAMES[language]
    elif name == "city" and ({"street_address", "address_line1"} & siblings.keys()):
        candidates = CITIES[language]
    elif name in {"street_address", "address_line1"} and "city" in siblings:
        number = sampler.randint(10, 399)
        candidates = [f"{road} {number}" if language == "ko" else f"{number} {road}"
                      for road in STREETS[language]]
    elif (name == "event_name" and "event_type" in siblings and isinstance(event_type, str)
          and event_type in EVENTS[language]):
        candidates = EVENTS[language][event_type]
    elif name == "location" and "event_name" in siblings and "event_type" in siblings:
        candidates = VENUES[language]
    elif (name == "message" and describes_rate_limit(description)
          and context.get("status_code") == 429 and type(context.get("retry_after_seconds")) is int):
        seconds = context["retry_after_seconds"]
        unit = "second" if seconds == 1 else "seconds"
        candidates = ([f"요청 한도를 초과했습니다. {seconds}초 후에 다시 시도해 주세요."] if language == "ko"
                      else [f"Request rate limit exceeded. Retry in {seconds} {unit}."])
    elif (name == "notice" and "capacity" in siblings
          and describes_event_notice(description)
          and all(isinstance(context.get(key), str) for key in ("event_name", "location"))
          and type(context.get("capacity")) is int):
        event, venue, capacity = (context[key] for key in EVENT_NOTICE_FIELDS)
        candidates = ([f"{venue}에서 ‘{event}’ 행사가 열립니다. 최대 {capacity}명까지 예약할 수 있습니다."] if language == "ko"
                      else [f"{event} is held at {venue}. Reservations are limited to {capacity} attendees."])
    else:
        return None
    sample = sampler.choice(candidates)
    if validator.is_valid(sample):
        return sample
    valid = [value for value in candidates if validator.is_valid(value)]
    return sampler.choice(valid) if valid else None
