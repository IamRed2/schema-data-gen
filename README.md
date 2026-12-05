# JSON Schema 기반 합성 데이터 생성기

현재 버전은 **0.1.1**입니다.

이 프로젝트의 대부분의 작업은 OpenAI Codex를 활용해 진행했습니다. 여기에는 코드 개발, 문서 작성, 생성 결과 검증이 포함됩니다.

## 라이선스

이 저장소의 코드는 [Apache License 2.0](LICENSE)을 따릅니다. 배포한 LoRA 어댑터와 Google의 Gemma 기본 모델에도 Apache-2.0이 적용됩니다. [LoRA 모델 카드](https://huggingface.co/amugerna/schema-data-gen-gemma4-e2b/tree/v0.1.0) · [Gemma 모델 카드](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf)

필드의 `description`과 같은 레코드 안의 다른 필드를 참고해 합성 데이터를 생성합니다. 스키마 설명은 한국어와 영어로 작성할 수 있으며, 생성할 자연어 값의 언어는 `--language ko` 또는 `--language en`으로 지정합니다.

AI에 프롬프트를 입력해 바로 쓸 JSON Schema를 만들고 싶다면 [복사해 쓰는 스키마 생성 프롬프트](docs/schema-prompt-template.md)를 참고하세요. 데이터 목적과 필요한 필드 같은 대괄호 안의 항목만 바꿔 사용합니다.

필드를 생성할 때는 스키마의 제목·설명과 일부 필드의 경로·타입·설명을 요약해 함께 전달합니다. 모델은 전체 레코드의 용도를 참고할 수 있고, 이미 생성한 값은 기존과 같이 별도의 문맥으로 전달합니다.

`description`에는 필드의 의미, 표시 위치, 다른 필드와의 관계를 적습니다. 예를 들어 고객 문의 본문은 `고객 문의 본문. category에 해당하는 문제와 고객이 요청한 조치를 포함합니다.`로 정의할 수 있습니다. 검증 가능한 길이와 범위는 `minLength`, `maxLength`, `minimum`, `maximum` 같은 스키마 키워드로 지정합니다.

생성기에 전달할 앞선 필드를 명시하려면 문자열 스키마에 `"x-context-fields": ["additional_days"]`처럼 적습니다. 목록의 키는 해당 필드보다 먼저 생성되어야 합니다. 이 확장이 없으면, 지원하는 날짜·기간 후보가 여러 개이고 설명에서 한 가지 역할을 뚜렷하게 지정할 때만 해당 후보를 선택합니다. 설명이 모호하면 원래 문맥을 사용합니다. 이 선택은 모델 입력에 적용됩니다.

## 실행

Python 3.10 이상이 필요합니다. Windows에서는 [llama.cpp 릴리스](https://github.com/ggml-org/llama.cpp/releases)에서 Gemma 4를 지원하는 `llama-server.exe`와 DLL을 받아 `runtime/llama.cpp/`에 둡니다. 검증에 사용한 버전은 b12502입니다. GGUF는 `models/model.gguf`로 저장하거나 `--model`에 경로를 지정합니다. CLI가 필요한 동안 로컬 작업 서버를 실행합니다.

권장 모델은 [Gemma 4 E2B IT QAT Q4_0](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf)입니다. 텍스트 생성에 사용하는 GGUF 파일은 약 3.35 GB입니다. 배포 검증은 기본 모델로 진행했습니다. 문의용 LoRA는 별도로 평가한 선택 사항입니다.

```powershell
py -m pip install -r requirements.txt
py generate.py examples/support.ko.schema.json
py generate.py examples/support.en.schema.json
```

Windows에서는 배치 파일에도 같은 인수를 넘길 수 있습니다. 상대 경로는 명령을 실행한 폴더를 기준으로 해석합니다.

```powershell
.\generate.bat examples/support.ko.schema.json
```

필수 인수는 스키마 파일 경로 하나입니다. 파일명이 `.en.schema.json` 또는 `.en.json`으로 끝나면 영어를, 그 외에는 한국어를 기본으로 사용합니다. `--language`로 바꿀 수 있습니다. `--out`을 생략하면 표준 출력으로 보냅니다.

최소 실행 구성은 `generate.py`, `schema_generator/`, `requirements.txt`, 사용할 스키마 파일입니다. 모델 호출이 필요한 스키마에는 `models/model.gguf`와 `runtime/llama.cpp/llama-server.exe` 및 해당 런타임 DLL을 준비합니다. Linux 실행 파일은 `llama-server`입니다. `generate.bat`은 Windows 단축 명령을 쓸 때만 필요합니다.

GGUF는 모델 가중치 파일입니다. 자연어 생성에는 이를 읽고 실행하는 런타임이 필요합니다. 이 프로젝트는 GGUF 실행에 llama.cpp를 사용합니다. Python 규칙으로 모든 값을 만들 수 있는 스키마는 모델과 llama.cpp 없이 실행됩니다.

`--count`를 생략하면 5건, `--seed`를 생략하면 42를 사용합니다. 값 단위 생성에서는 문자열 길이 제한을 가능한 경우 모델 출력에도 적용합니다. 범위나 배수가 지정된 수치, 불리언, null, 지원하는 문자열 형식은 Python에서 먼저 생성합니다. 모든 필드가 이 경로로 처리되면 모델 파일 없이 실행할 수 있습니다.

기본 출력은 UTF-8 JSON 배열입니다. 대량 생성에서 `--format jsonl --out outputs/records.jsonl`을 지정하면 완료된 레코드를 한 줄씩 기록합니다. 실행을 시작할 때 출력 파일을 덮어쓰며, 중간에 실패해도 이미 기록한 줄이 남습니다. Python이 객체·배열을 만들고, 모델이 생성한 값은 스키마 타입에 맞게 파싱합니다. 각 값과 최종 레코드를 검증하며, 모델 값이 검증에 실패하면 해당 필드만 최대 세 번 요청합니다. 날짜를 재현하려면 시드와 함께 `--reference-date YYYY-MM-DD`를 지정합니다.

입력부터 저장까지의 세부 순서는 [데이터 생성 순서와 방식](docs/data-generation-flow.md)에 정리했습니다.

## 필드 단위 생성

Intel NPU·GPU 생성과 GPU 학습 설정은 [가속 장치 실행 방법](docs/accelerators.md)을 참고합니다.

필드명과 설명을 함께 읽어 값을 생성합니다. `name`, `age`처럼 의미가 분명한 필드는 설명을 생략할 수 있습니다. 설명은 의미와 출력 형태를 구체화합니다. 이름·나이는 설명을 생략하고 직업·자기소개에는 설명을 붙인 예제는 `examples/person.schema.json`입니다.

기본값인 `--mode auto`와 `--mode field`는 모두 Python 구조 생성 경로를 사용합니다. 규칙으로 처리하기 어려운 필드는 필드명과 설명, 타입, 앞서 생성한 관련 값을 모델에 전달합니다. 모델은 JSON 문자열 하나에 값의 텍스트를 담습니다. 정수 필드에서 모델이 `"27"`을 반환하면 Python이 정수로 변환합니다. 문자열 필드는 텍스트를 그대로 사용합니다.

```powershell
py generate.py training/inventory-label.schema.json --count 4 --language ko --out outputs/inventory.ko.json
```

객체·배열·문자열·정수·실수·불리언·null 및 타입 목록을 지원합니다. `enum`과 `const`는 Python이 허용된 값을 선택합니다. 객체는 선택 필드도 가능한 경우 생성하고, 생성할 수 없거나 `maxProperties`에 걸리는 선택 필드는 생략합니다. 배열 길이는 최소·최대 제약을 지키면서 기본적으로 0~3개에서 선택합니다. `prefixItems`가 있으면 그 길이도 고려합니다. 참조, 조합, 조건부 스키마 등 아직 지원하지 않는 생성 제약은 오류로 알립니다. 최종 객체·배열의 제약을 만족하지 못하면 오류를 반환합니다.

기존 레코드 전체 생성은 `--mode record`로 비교할 수 있습니다. 값 단위 경로는 매 값마다 실행 파일을 호출하므로 모델 로딩 시간이 누적됩니다. 이전 필드 모드의 속도 측정치는 이 구현의 성능을 나타내지 않습니다.

[필드 단위 생성 비교 결과](benchmark-results/field-v2/README.md)에서 같은 0.6B 모델을 사용한 처리량과 샘플을 확인할 수 있습니다.

기본 위치에 llama-server가 있으면 값 생성에서 자동으로 선택합니다. 다른 위치의 서버는 `--server-runner`로 지정합니다. [GGUF 가속 실행 방법](docs/accelerators.md)

## 선택 사항인 Gemma LoRA

[공개 어댑터](https://huggingface.co/amugerna/schema-data-gen-gemma4-e2b/tree/v0.1.0)의 `adapter-lr.gguf`는 위에서 안내한 Gemma QAT GGUF와 함께 사용하는 문의 생성 실험용 가중치입니다. 아래 명령은 어댑터를 기본 강도인 1.0으로 적용합니다.

```powershell
py generate.py examples/support.ko.schema.json --server-runner runtime/llama.cpp/llama-server.exe --model models/model.gguf --adapter models/adapter-lr.gguf --out outputs/support-lora.ko.json --count 4 --language ko
```

[학습 실행 방법](training/README.md)에 공개 Gemma 어댑터 재현 조건과 이전 학습 절차를 정리했습니다.

`training/maintenance.schema.json`과 `training/maintenance-request.schema.json`은 학습에 사용하지 않은 비교용 스키마입니다. 두 파일은 `notice`의 설명만 달라서, 같은 필드에서 관리자의 점검 안내와 입주자의 수리 요청이 각각 생성되는지 확인할 수 있습니다. `ko`와 `en`에서 각각 언어, 작성자 역할, 시설 유형, 문장 자연스러움을 확인합니다.

## 샘플 확인

`support.ko.schema.json`과 `support.en.schema.json`에 각각 `--language ko`와 `--language en`을 적용해 네 가지 조합을 실행합니다. `category`에는 스키마에 정의된 `refund` 또는 `delivery`가 나오고, `message`는 해당 주제의 구체적인 고객 문의여야 합니다. 자연어의 언어와 설명 부합 여부는 샘플을 읽어 확인합니다. 설명만 “상담원이 고객에게 보낸 답변을 한 문장으로 작성한다”로 바꿔 생성된 문장의 역할이 바뀌는지도 확인할 수 있습니다.

## 백본 비교

[관련 프로젝트와 데이터 조사](docs/model-research.md)에 후보와 평가 기준을 정리했습니다. 비교할 모델 GGUF를 준비한 뒤 실행합니다.

[학습 데이터 선정 문서](docs/training-data-plan.md)에 구조화 생성·다국어 자료의 우선순위와 가공 방법을 정리했습니다.

```powershell
py tools/benchmark.py --candidate models/qwen3.5-0.8b-q4.gguf --out benchmark-results/backbone-v2 --count 4
```

새 결과 폴더에 `summary.json`과 조합별 생성 샘플이 저장됩니다. 이전 Qwen LoRA를 비교할 때는 `--baseline`에 해당 Qwen GGUF의 경로를, `--baseline-adapter`에 어댑터 경로를 함께 지정합니다.

같은 모델에서 레코드 전체와 필드 단위 생성을 비교하려면 아래와 같이 실행합니다. `--case`를 생략하면 전체 스키마로 평가합니다.

```powershell
py tools/benchmark.py --candidate models/model.gguf --candidate-mode field --case inventory-label --case activity-title --case inventory-note --out benchmark-results/field-v3 --count 4
```

## 폴더 구성

[프로젝트 구조와 처리 흐름](docs/project-structure.md)에 각 파일이 하는 일과 연결 관계를 정리했습니다.

- 프로젝트 루트에 실행 스크립트와 GGUF 모델을 둡니다.
- `runtime/llama.cpp/`에 추론 실행 파일과 DLL을 둡니다.
- `examples/`는 실행 예제, `training/`은 학습 데이터와 평가용 스키마입니다.
- `outputs/`는 생성된 사용자 JSON, `benchmark-results/`는 비교 결과와 샘플입니다.
- `docs/`는 조사와 평가 기준, `.training/`은 학습 환경과 별도로 보관한 런타임 구성 요소입니다.
