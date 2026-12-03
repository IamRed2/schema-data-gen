# 학습 실행

장시간 GPU 학습은 [Colab T4와 WSL SSH 실행 절차](../docs/colab-training.md)를 기본으로 사용합니다. 아래 로컬 실행법은 Intel Arc 검증에도 사용할 수 있습니다.

`source/schema-context-examples.json`에는 전체 스키마의 제목과 용도를 읽어 제목·본문을 생성하는 예제가 있습니다. 생성기와 같은 스키마 요약 함수를 사용하며, 현재 대상 필드의 정답과 아직 생성되지 않은 값은 입력 문맥에 넣지 않습니다. 이 파일은 학습 48건과 별도 평가 16건을 제공합니다.

`source/record-role-contrasts.json`은 동일한 사실을 제공하고 필드 설명에서 요구하는 역할을 바꾸는 한국어·영어 대조 예제입니다. 시작과 마감 시각, 추가와 총 소요 기간, 현재와 요청 상태를 다룹니다. 특정 사실에 근거한 문장 생성과 최소 변경 평가 설계를 참고해 직접 작성했습니다. [ToTTo](https://aclanthology.org/2020.emnlp-main.89/) · [Contrast Sets](https://arxiv.org/abs/2004.02709)

이 파일은 학습 6개 도메인 96건과 평가 3개 도메인 48건을 제공합니다. 본문 학습에는 정답 제목을 넣고, 종단 간 평가에서는 생성된 제목을 넣습니다.

`source/fact-grounding-examples.json`은 시작·마감 중 올바른 날짜와 시각을 선택하고, 총기간을 안내할 때 기존 예상 기간이나 다른 작업의 기간을 덧붙이지 않는 예제를 제공합니다. 입력의 어느 사실이 문장을 뒷받침하는지 표시하는 데이터 설계와 숫자·문맥 오류를 구분하는 평가를 참고해 한국어와 영어로 직접 작성했습니다. [ToTTo 입력 오류 분석](https://aclanthology.org/2024.naacl-long.408/) · [Accuracy Evaluation Shared Task](https://aclanthology.org/2021.inlg-1.23/) · [Logic2Text](https://aclanthology.org/2020.findings-emnlp.190/)

이 파일은 학습 4개 도메인 32개 필드와 평가 2개 도메인 16개 필드를 제공합니다. 추가 평가 전용 파일인 `source/fact-grounding-holdout.json`에는 날짜가 서로 다른 포트폴리오 업로드 마감과 검토 시작, 기존 예상 기간이 없는 자료 디지털화 일정과 별도 검수 기간을 담았습니다. 평가 2개 도메인에서 16개 필드를 더해 전체는 학습 602건, 평가 262건입니다.

비교 스크립트에 `--source`로 위 파일 중 하나를 지정하면 평가 레코드의 필드 설명과 두 모델의 실제 출력을 저장합니다. 시각 평가는 날짜·시각과 역할을 모두 확인하고, 기간 평가는 필요한 일수와 추가로 언급된 수치가 각각 입력에 근거하는지 확인합니다.

날짜·기간 본문 중 일부는 참조 키를 선택하고 문장 틀을 출력하는 예제로도 학습합니다. 예를 들어 `회의록 디지털화에는 총 {{revised_days}}일이 걸립니다.`에서 Python이 원래 값으로 치환합니다. 정답 키는 `source/fact-template-references.json`에 있으며, 학습 입력은 스키마의 필드명·설명과 사실값으로 구성합니다. 기존 값 생성 예제에 학습 48건과 평가 32건의 문장 틀 예제를 추가해 최신 전체 데이터는 학습 650건, 평가 294건입니다.

`benchmark-results/record-role-v1/fact_templates.py`에서 평가용 설명·후보마다 선택된 키와 치환된 문장을 저장합니다. 로컬에서는 문장 틀로 학습한 어댑터와 `generate.py --fact-templates`를 사용합니다. 스키마에는 표준 JSON Schema의 속성 및 `description`을 그대로 사용합니다. 생성기는 날짜·기간을 요청하는 문장 설명을 감지하고, 해당 문자열 필드보다 먼저 생성된 형제 값에서 날짜와 기간 후보를 추립니다. 후보가 없거나 제목에 해당하면 기존 값 생성 경로를 사용합니다.

업로드 마감이나 전체 일수만 요청하고 참조 값이 하나로 정해지는 경우 Python이 본문을 직접 만듭니다. 그 외의 템플릿 대상은 모델이 후보 키가 들어간 틀을 생성하고 Python이 검증 후 값을 삽입합니다. 재시도 한도를 넘긴 경우 오류를 반환합니다.

```powershell
py generate.py <스키마 파일> --language ko --fact-templates --model .training/exaone-4.0-1.2b-q4.gguf --adapter models/exaone-fact-templates-v1-lora.gguf --server-runner .training/llama-vulkan/llama-server.exe --device gpu --out outputs/records.json
```

프로젝트 루트에서 아래 명령을 실행합니다. 학습 코드는 `training/train.py`이며 현재 값 단위 생성과 같은 프롬프트를 사용합니다. 이름·설명·타입·문맥·출력 언어를 입력받고 값 하나를 JSON 문자열로 반환하도록 학습합니다.

## 폴더

공개 운영 데이터는 `source/nyc311-public.json`과 `source/usgs-public.json`에 보관합니다. NYC 311은 2025년 1월 접수 기록에서 기관·문제 유형·세부 유형·상태로 집계한 상위 250개 조합입니다. 접수 식별자·주소·자유 서술은 요청하지 않았습니다. USGS는 같은 기간의 규모 5 이상 관측을 시간순으로 요청한 첫 100개입니다. 입력 사실은 두 자료에서 가져오고, 영어와 한국어 요약 정답은 프로젝트에서 규칙으로 작성했습니다. 기관 코드와 지명은 원문 표기를 유지했습니다. [NYC 311 운영 데이터](https://data.cityofnewyork.us/Social-Services/311-Service-Requests/erm2-nwe9) · [USGS Catalog API](https://earthquake.usgs.gov/fdsnws/event/1/)

NYC는 문제 유형, USGS는 UTC 관측 날짜로 분리했습니다. 같은 기록의 두 언어는 같은 분할에 있습니다. 이 자료에서 학습용 필드 570건, 평가용 필드 130건을 추가해 전체 학습 1,244건, 평가 436건입니다. 초기 레코드 예제도 현재 생성 순서를 따라 해당 시점에 존재하는 값만 입력하도록 변환했습니다.

고객 문의·상담원 답변 대조 쌍은 `source/support-speaker-pairs.json`에 있습니다. 같은 제목과 분류에서 작성자와 요청 조치가 달라지는 한국어·영어 예제를 학습 24건과 평가 12건으로 추가했습니다. 최신 데이터는 학습 674건, 평가 306건입니다. 평가용 미수령·반품 배송비·이전 번호 인증 사례는 도메인 단위로 분리했습니다.

- `train/values.jsonl`은 학습용입니다.
- `test/values.jsonl`은 가중치 업데이트에 사용하지 않는 평가용입니다.
- `source/record-examples.json`은 기존에 직접 작성한 원본입니다.
- `prepare_data.py`는 원본을 변환하고 예제 데이터를 추가합니다. 실행하면 train·test 파일과 manifest를 다시 씁니다.
- `manifest.json`에는 건수와 분할 그룹을 기록합니다.

같은 도메인과 설명 번역 변형은 같은 분할에 두었습니다. 이 test 분할은 값 단위 학습의 평가용이며, 초기 원본 일부는 이전 레코드 단위 LoRA에 사용됐습니다.

- `source/e2e-selected.jsonl`은 Ondřej Dušek, David M. Howcroft, Verena Rieser의 정제된 E2E NLG 학습 CSV에서 고른 영어 식당 소개 16건입니다. 원문을 정답으로 유지하고 입력 속성 이름을 현재 형식에 맞게 바꿨습니다. 식당별 한 건을 선택하고, 이름·음식 종류·지역과 존재하는 추가 속성이 모두 정답에 문자로 등장하는 행을 골랐습니다. 각 행에 원본·리비전·행 번호·라이선스를 남겼습니다. [원본과 논문 정보](https://github.com/tuetschek/e2e-cleaning) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- `source/context-library.schema.json`은 학습용입니다. 지점·책 제목·연장 일수를 모두 써야 하는 한국어·영어 중첩 안내 예제를 담았습니다.
- `source/context-event.schema.json`은 평가용입니다. 행사명과 정확한 좌석 수를 한 문장에 반영하고, 관련 태그 두 개를 생성합니다. `source/context-examples.json`에 두 스키마의 입력과 정답 레코드가 있습니다.

공개 예제를 다시 선별하려면 해당 리비전에서 `cleaned-data/train-fixed.no-ol.csv`를 받아 `py training/import_e2e.py <CSV 경로>`를 실행합니다. 일반적인 학습 데이터 재생성에는 저장된 선별 파일을 사용합니다.

범위 학습에는 같은 필드명에 서로 다른 범위를 준 예제가 있습니다. 정수와 소수의 상한·하한, 경곗값 제외, 배수, 문자열 길이를 포함합니다. 평가용 정원 예제는 학습에서 제외했습니다.

`source/temporal-examples.json`은 Python이 준비한 날짜와 기간을 자연어 필드에 반영하는 예제입니다. 학습 32건은 제작 지연·전시·라이선스·서비스 점검이고, 평가 16건은 지원금 일정·기기 수리입니다. 한국어와 영어를 같은 수로 넣었습니다. 개막과 폐막, 갱신 시작과 만료, 기존 예상 대비 추가 소요와 오늘부터 남은 기간을 구분합니다. ISO 날짜, 윤일, 연도 경계, 자정을 넘는 한국 표준시 점검을 포함합니다.

## 카테고리별 분석 데이터

원래 문맥에 날짜·기간 역할을 자연어로 풀어 쓴 학습 전용 변형 64건을 추가했습니다. 원본 요청도 함께 유지합니다. 설명이 요구하는 정답 키만 골라 보여 주지 않고, 입력에 존재하는 날짜와 기간의 역할을 모두 표시합니다.

`source/category-examples.json`에서 능력 6개를 다룹니다. 능력별 학습 32건과 평가 16건이 있고 양쪽 모두 한·영 동수입니다. 한 능력의 학습 도메인 두 개와 평가 도메인 하나는 서로 겹치지 않습니다. 평가도 동일하게 정의한 능력과 일부 설명 표현을 사용하므로, 새로운 제품·기능·문맥 값에 대한 전이를 확인하는 세트입니다.

| 카테고리 | 판정할 내용 | 평가 도메인 |
|---|---|---|
| `temporal_role` | 같은 날짜 후보 중 접수 시작일과 제출 마감일을 구분 | 포트폴리오 접수 |
| `quantity_unit` | 현재 수치와 전체 수치를 구분하고 단위를 유지 | 배터리 에너지 |
| `speaker_role` | 이용자의 수령 문의와 담당자의 승인 안내를 구분 | 도매 견본 |
| `state_polarity` | 현재 활성화 상태와 반대 방향의 변경 요청을 구분 | 미디어 공유 |
| `fact_selection` | 문맥에서 요청된 수령 또는 반납 장소를 골라 사용 | 축제 장비 |
| `output_form` | 같은 필드에서 한 단어 품목명과 재질을 포함하는 구를 구분 | 미술용품 재고 |

새 행에는 최상위 `analysis`가 있습니다. `category`, `domain`, `form`으로 점수를 집계하고 `request.output_language`로 언어를 나눌 수 있습니다. `pair_id`별로 같은 문맥의 두 설명을 묶고, `variant`와 `focus_keys`로 각각 반영할 문맥 키를 확인합니다. 예를 들어 `variant=1`에서 `opens_on`, `variant=2`에서 `closes_on`을 평가할 수 있습니다. `focus_keys`는 검수를 돕는 메타데이터이며 학습·추론 프롬프트에는 포함되지 않습니다. 기존 행에는 `analysis`가 없으므로 이전 평가와 구분해서 집계할 수 있습니다.

## 환경 준비

학습에는 Python 3.12를 권합니다. 프로젝트에 이미 준비한 `.training/venv`와 `.training/base`를 사용할 수 있습니다. 새 환경을 만들 때는 다음을 실행합니다.

```powershell
py -3.12 -m venv .training/venv
. .training/venv/Scripts/Activate.ps1
py -m pip install -r training/requirements.txt
```

CPU용 PyTorch를 선택하려면 학습 의존성 설치 전에 아래 명령을 실행합니다.

```powershell
py -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

아래의 초기 Qwen 학습 예제는 Hugging Face 형식의 Qwen3-0.6B 원본 가중치를 사용합니다. `.training/base/`에 `config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`을 준비합니다. 배포한 Gemma 어댑터를 다시 학습하려면 [공개 Gemma 어댑터 재현](#공개-gemma-어댑터-재현)을 참고합니다.

## 실행

### 로컬 LoRA 학습부터 생성 검증까지

학습 의존성이 설치된 환경에서 같은 원본 체크포인트의 Hugging Face 폴더와 추론용 GGUF를 지정합니다. 출력은 실행마다 새 경로를 사용합니다. 기본 입력은 저장소의 학습·평가 JSONL이며, 각각 `--data`와 `--test-data`로 바꿀 수 있습니다.

```powershell
. .training/venv/Scripts/Activate.ps1
py tools/training_run.py --base .training/base --model models/model.gguf `
  --converter .training/llama.cpp-b12502/convert_lora_to_gguf.py `
  --out outputs/training-run-001
```

학습 장치는 `--train-device`로 지정합니다. 로컬 GPU 추론에는 `--server-runner .training/llama-vulkan/llama-server.exe --device gpu`를 추가합니다.

`run.json`에 단계별 명령과 종료 코드가 기록됩니다. 각 단계의 출력은 `train.log`, `convert.log`, `check.log`에 저장됩니다. 학습 지표는 `adapter/metrics.json`에 있고, 생성 결과와 생성기가 출력한 오류 메시지는 `samples/`에 있습니다. 실패하면 해당 단계의 로그가 남고 명령은 오류 코드로 종료합니다. 스키마 검사 통과 후 한국어·영어, 카테고리와 본문 일치, 고객·상담원 화자는 샘플에서 확인합니다.

### 학습만 실행

```powershell
. .training/venv/Scripts/Activate.ps1
py training/prepare_data.py
py training/train.py --steps 48 --out .training/value-adapter-v1
```

`--data`와 `--test-data`로 입력 파일, `--base`로 원본 모델 경로, `--threads`로 CPU 스레드 수를 지정할 수 있습니다. 출력 폴더는 새 경로를 사용합니다. 마지막에 LoRA 가중치와 `metrics.json`을 저장합니다. test의 평균 토큰 손실은 정답 문자열 예측 지표입니다. 생성 값의 자연스러움은 실제 추론 샘플에서도 확인합니다.

`--last-blocks 1`은 마지막 Transformer 블록의 원본 가중치를 직접 학습합니다. 나머지 가중치는 고정하고, 변경한 블록만 `updated-blocks.safetensors`에 저장합니다. 이 파일은 같은 Hugging Face 원본 가중치에 덮어 적용하며, GGUF용 `--adapter` 옵션은 LoRA 파일에 사용합니다. `--learning-rate`를 생략하면 직접 학습은 `1e-5`, LoRA는 `3e-4`를 사용합니다. `metrics.json`에서 학습 가능 파라미터 수와 GPU 동기화를 포함한 학습 루프 시간을 확인할 수 있습니다.

`--precision bf16`은 고정 가중치를 BF16으로 보관하고 훈련 연산에 BF16 자동 혼합 정밀도를 적용합니다. 학습 가중치와 AdamW 업데이트는 FP32를 유지합니다. 아래처럼 `--last-blocks 1 --with-lora`를 쓰면 마지막 블록은 직접 학습하고 앞 블록의 `q_proj`·`v_proj`에는 LoRA를 적용합니다. 결합 체크포인트를 쓸 때는 원본에 `updated-blocks.safetensors`를 먼저 적용하고 같은 폴더의 LoRA를 불러옵니다.

Colab Tesla T4에서는 `--device cuda --precision fp16`으로 고정 가중치를 FP16으로 불러오고 학습 가중치에는 FP32와 그래디언트 스케일링을 사용합니다. `--gradient-checkpointing`은 역전파에서 중간 연산을 다시 수행해 GPU 메모리 사용량을 줄입니다.

Gemma 고객 문의 데이터는 `training/grouped_support.py --extra-source training/source/support-ticket-requests-v2.json --out <새 폴더>`로 기본 학습 36행에 새 상황 24행을 추가합니다. 새 상황은 언어별로 지정된 우선순위 하나를 사용합니다. 초기 데이터 확장 비교에는 36스텝, 배치 크기 2, 학습률 0.0001을 사용했습니다.

GGUF 비교에서 `training/evaluate_grouped_support.py --compare-adapters`에 기본 모델과 이전·후보 어댑터를 전달하면 세 모델이 같은 생성 입력을 사용합니다. `--seed 73 --seed 2026 --seed 9001 --heldout-seed 42`는 언어마다 기존 30건과 학습에 포함되지 않은 문제 설명 6건을 비교합니다. 결과 JSONL에서 `heldout`으로 추가 사례를 식별할 수 있습니다.

```powershell
. .training/xpu-venv/Scripts/Activate.ps1
py training/train.py --base .training/exaone-base --device xpu --precision bf16 --steps 24 --last-blocks 1 --with-lora --out .training/exaone-hybrid-smoke-v1
```

## 데이터 형식

한 줄에 JSON 객체 하나를 저장합니다. `request`는 `schema_generator/value_generator.py`가 모델에 전달하는 입력과 같은 형식입니다. `target`은 항상 문자열입니다. 정수 정답도 `"27"`, 불리언 정답도 `"true"`로 저장하며 학습 전에 타입 파싱과 스키마 검증을 합니다.

```json
{"id":"age-en-1","source":"project-authored","split_group":"person","request":{"field_name":"age","path":"$.age","field_schema":{"type":"integer","minimum":18,"maximum":90},"target_type":"integer","context":{},"output_language":"English"},"target":"27"}
```

## GGUF 변환과 사용

전체 상황을 읽는 학습 예제는 `source/scenario-examples.json`에 있습니다. 같은 상황에서 제목과 안내문을 각각 요청하고, 같은 요청에서 주제와 수치가 바뀐 상황도 포함합니다. 현장 적용 시 `--scenario`로 입력한 자연어 상황이 모든 값 생성 요청에 전달됩니다.

```powershell
py generate.py training/source/context-event.schema.json --adapter models/schema-value-scenario-lora.gguf --scenario "초보자 대상 도자기 컵 만들기 체험입니다. 앞치마와 재료가 제공됩니다." --language ko --count 1
```

현재 준비된 llama.cpp 변환 소스를 사용하는 예시입니다. 학습용 가상환경이 활성화된 상태에서 실행합니다.

```powershell
py .training/llama.cpp-b12502/convert_lora_to_gguf.py --base .training/base --outtype f16 --outfile models/schema-value-lora.gguf .training/value-adapter-v1
py generate.py examples/person.schema.json --adapter models/schema-value-lora.gguf --count 2 --language ko --out outputs/person.json
```

변환 도구를 다른 위치에 준비했다면 해당 경로로 바꿉니다. 새 어댑터는 기존 기본 GGUF와 함께 사용합니다.

## 공개 Gemma 어댑터 재현

Colab T4에 [Gemma 4 E2B IT QAT 비양자화 원본](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-unquantized)을 `/content/gemma-base`에 준비합니다. 공개 `v0.1.0` 어댑터는 학습 60행, 검증 6행, 36스텝, 배치 크기 2, 학습률 **0.00003**으로 학습했습니다. 프로젝트 루트에서 아래 명령을 실행합니다. Colab Linux에서는 `python`으로 실행합니다.

재현에 사용한 Colab 환경은 PyTorch 2.14.1+cu130, Transformers 5.22.1, PEFT 0.21.2, torchao 0.18.0입니다. 기존 `training/requirements.txt`의 Transformers 4.x 설정은 초기 백본 실험용입니다. GGUF 변환 스크립트는 llama.cpp b12502 소스에서 준비합니다.

```bash
python training/grouped_support.py --extra-source training/source/support-ticket-requests-v2.json --out /content/gemma-data
python training/train.py --base /content/gemma-base --data /content/gemma-data/train.jsonl --test-data /content/gemma-data/test.jsonl --out /content/gemma-adapter --device cuda --precision fp16 --gradient-checkpointing --steps 36 --batch-size 2 --learning-rate 0.00003
python /content/llama.cpp-b12502/convert_lora_to_gguf.py --base /content/gemma-base --outtype f16 --outfile /content/adapter-lr.gguf /content/gemma-adapter
```

변환 후 어댑터는 [Gemma QAT Q4_0 GGUF](https://huggingface.co/google/gemma-4-E2B-it-qat-q4_0-gguf)와 함께 사용합니다. [공개 모델 카드](https://huggingface.co/amugerna/schema-data-gen-gemma4-e2b/tree/v0.1.0)에서 가중치와 평가 결과를 확인할 수 있습니다.
