"""Compare grouped ticket generation with and without shared facts."""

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
from schema_generator.value_generator import GenerationValidator
from tools.compare_grouped import checks, trial
from training.grouped_support import grouped_request
from training.train import example_messages


# Each category has two contrasting issues, with independent issue and action checks.
CASES = {
    "ko": (
        ("delivery", "택배 추적이 이틀째 갱신되지 않음", "도착 예정일 확인", r"추적|운송장", r"도착|예정"),
        ("delivery", "택배가 다른 집에 배달됨", "택배 회수 후 재배송 요청", r"오배송|다른\s*(?:집|주소|곳)|잘못", r"회수|재배송|다시\s*보내"),
        ("account", "비밀번호를 잊어 계정에 로그인하지 못함", "비밀번호 재설정 링크 요청", r"비밀번호|암호", r"재설정|초기화"),
        ("account", "로그인 인증 코드가 휴대폰에 오지 않음", "인증 코드 재발송 요청", r"인증\s*(?:코드|번호)|인증 문자", r"재발송|다시\s*보내"),
        ("refund", "연장 보증 비용이 두 번 청구됨", "중복 청구 한 건 환불 요청", r"중복|두\s*번|이중", r"환불"),
        ("refund", "받은 가방 지퍼가 고장 남", "교환 없이 상품 금액 환불 요청", r"지퍼|불량|고장", r"환불"),
    ),
    "en": (
        ("delivery", "Parcel tracking has not updated for two days", "Ask for the estimated arrival date", r"track(?:ing)?", r"arriv|estimated|delivery date"),
        ("delivery", "The parcel was delivered to the wrong home", "Ask support to retrieve and redeliver it", r"wrong|misdeliver|different address", r"retriev|redeliver|collect|deliver it again"),
        ("account", "The customer forgot their account password", "Request a password reset link", r"password", r"reset"),
        ("account", "The login verification code never arrived", "Ask for the code to be sent again", r"verification|code|OTP", r"resend|send.{0,25}again|new code"),
        ("refund", "An extended warranty was billed twice", "Request a refund for one duplicate charge", r"twice|duplicat|double", r"refund"),
        ("refund", "The zipper on the delivered bag is broken", "Request a refund for the item", r"zipper|defect|broken", r"refund"),
    ),
}


def evaluate(generate, mode, language, schema, seeds, output):
    validator = GenerationValidator(schema)
    for seed in seeds:
        rng = random.Random(seed)
        for index, (category, issue, action, issue_pattern, action_pattern) in enumerate(CASES[language]):
            facts = {"category": category, "priority": rng.choice(("low", "normal", "high")), "resolution": None}
            row = {"seed": seed, "index": index, "facts": facts, "issue": issue, "action": action, "attempts": []}

            def run(request, attempt_seed, *, output_schema):
                context = {key: request["context"][key] for key in ("category", "priority")}
                if mode == "shared":
                    context["event"] = issue
                    context["requested_action"] = action
                prompt = grouped_request(output_schema, context, request["output_language"])
                if "previous_validation_error" in request:
                    prompt["previous_validation_error"] = request["previous_validation_error"]
                attempt = {"seed": attempt_seed, "feedback": request.get("previous_validation_error")}
                row["attempts"].append(attempt)
                value = generate(prompt, attempt_seed, output_schema=output_schema)
                attempt["response"] = value
                return value

            started = perf_counter()
            try:
                record = trial(run, schema, facts, ("subject", "message"), language, rng.randrange(2**31 - 3), True)
                error = next(validator.iter_errors(record), None)
                if error:
                    raise ValueError(error.message)
                row["record"] = record
                row["checks"] = checks("support-ticket", record, schema, language)
                row["fact_match"] = all(re.search(issue_pattern, record[field], re.I) for field in ("subject", "message"))
                row["action_match"] = bool(re.search(action_pattern, record["message"], re.I))
            except (RuntimeError, ValueError) as error:
                row["error"] = str(error)
            row["seconds"] = round(perf_counter() - started, 3)
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("base", "runner", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--seed", type=int, action="append")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with load_server_backend(args.runner.resolve(), args.base.resolve(), device="gpu",
                             format_messages=example_messages) as generate:
        for language in ("ko", "en"):
            schema_path = ROOT / f"training/test/schemas/support-ticket.{language}.schema.json"
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
            for mode in ("current", "shared"):
                with (args.out / f"{mode}-{language}.jsonl").open("w", encoding="utf-8") as output:
                    rows = list(evaluate(generate, mode, language, schema, args.seed or (42, 73, 2026), output))
                valid = [row for row in rows if "record" in row]
                aligned = sum(row["fact_match"] and row["action_match"] for row in valid)
                print(language, mode, "requested", len(rows), "schema", len(valid),
                      "facts_and_action", aligned, "retries", sum(len(row["attempts"]) - 1 for row in rows),
                      "median_s", round(median(row["seconds"] for row in rows), 3), flush=True)


if __name__ == "__main__":
    main()
