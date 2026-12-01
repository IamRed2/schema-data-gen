"""Convert public operational facts to bilingual field-generation examples."""

import hashlib
import json
from datetime import datetime, timezone

NYC_SOURCE = "https://data.cityofnewyork.us/Social-Services/311-Service-Requests/erm2-nwe9"
USGS_SOURCE = "https://earthquake.usgs.gov/fdsnws/event/1/"


def operational_records(source_dir):
    for index, row in enumerate(json.loads((source_dir / "nyc311-public.json").read_text(encoding="utf-8"))):
        problem, detail, agency = (row[key] for key in ("complaint_type", "descriptor", "agency"))
        count = int(row["case_count"])
        status = row["status"]
        group = "nyc311-" + problem.casefold()
        split = "test" if hashlib.sha256(group.encode()).digest()[0] < 51 else "train"
        facts = {"problem": problem, "detail": detail, "agency": agency, "status": status,
                 "request_count": count}
        en = (
            f"{agency} was listed on {count:,} requests for {problem} ({detail}) with status {status}.",
            f"For {problem} ({detail}), the data lists {count:,} requests under {agency} with status {status}.",
        )[index % 2]
        ko = (
            f"{agency} 담당 민원 중 ‘{problem}’의 ‘{detail}’ 유형에서 상태가 ‘{status}’인 건은 {count:,}건입니다.",
            f"‘{problem}’에서 ‘{detail}’로 분류되고 상태가 ‘{status}’인 {agency} 담당 민원은 {count:,}건입니다.",
        )[index % 2]
        yield split, group, index, NYC_SOURCE, facts, (
            ("English", "311 request totals", "Summarize the problem, detail, agency, status and request count.", en),
            ("Korean", "311 민원 집계", "민원 유형, 세부 유형, 기관, 상태, 건수를 한 문장으로 요약합니다.", ko),
        )

    observations = json.loads((source_dir / "usgs-public.json").read_text(encoding="utf-8"))
    cutoff = datetime.fromtimestamp(observations[80]["time"] / 1000, tz=timezone.utc).date()
    for index, row in enumerate(observations):
        place, magnitude, scale = (row[key] for key in ("place", "mag", "magType"))
        occurred_at = datetime.fromtimestamp(row["time"] / 1000, tz=timezone.utc)
        day = occurred_at.date().isoformat()
        facts = {"observation": {"place": place, "magnitude": magnitude, "magnitude_type": scale,
                                 "occurred_at": occurred_at.isoformat()}}
        group = "usgs-" + day
        split = "test" if occurred_at.date() >= cutoff else "train"
        yield split, group, index, USGS_SOURCE, facts, (
            ("English", "Earthquake observation", "Summarize the UTC date, recorded location and magnitude.",
             f"On {day} (UTC), a magnitude {magnitude:g} ({scale}) earthquake was recorded at {place}."),
            ("Korean", "지진 관측 기록", "UTC 기준 관측 날짜, 기록된 위치와 규모를 요약합니다.",
             f"UTC 기준 {day}, ‘{place}’에서 규모 {magnitude:g}({scale})의 지진이 관측되었습니다."),
        )
