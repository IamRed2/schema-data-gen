# Colab T4에서 학습하기

프로젝트 학습은 WSL Ubuntu에서 공식 Colab CLI로 관리한다. 아래 명령은 `schema-train` 세션과 ADC 인증이 유효한 상태를 기준으로 한다. 이 문서의 자동 하네스와 수동 학습 예제는 기존 EXAONE 실험용이다. 공개 어댑터는 [Gemma 재현 절차](../training/README.md#공개-gemma-어댑터-재현)를 사용한다.

## 하네스로 실행

WSL Ubuntu의 프로젝트 루트에서 실행한다. Colab CLI의 일회성 SSH 명령과 파일 전송을 사용한다. [Colab CLI 명령 안내](https://github.com/googlecolab/google-colab-cli#command-index)

```bash
python3 tools/colab_run.py --steps 2 --out outputs/colab-smoke-001
```

기본 세션은 `schema-train`, SSH 키는 `~/.ssh/id_ed25519_colab`이다. `--session`과 `--ssh-key`로 바꿀 수 있다. 사용할 T4 세션이 없다면 먼저 `colab --auth adc new -s schema-train --gpu T4`로 준비한다. 전체 LoRA 학습에는 `--steps 415`와 새 출력 경로를 지정한다. 결합 모델에는 `--hybrid`를 추가한다.

하네스는 현재 작업 트리의 코드와 학습·평가 JSONL을 묶어 전송하고, 원격 환경 준비와 CUDA 학습을 실행한 뒤 체크포인트를 내려받아 검사한다. 출력 폴더의 `checkpoint.zip`에 가중치가 있고, `metrics.json`에서 학습 지표를 바로 볼 수 있다. 실패한 단계는 `run.json`과 단계별 로그에서 확인할 수 있다. 내려받은 LoRA의 GGUF 변환과 로컬 생성 검증은 [학습 안내](../training/README.md#gguf-변환과-사용)를 참고한다.

기본 터미널 출력은 단계 시작과 최종 결과만 표시한다. 전체 Colab 출력은 단계별 로그에 저장되며, 터미널에서 실시간으로 보려면 `--verbose`를 추가한다.

## 수동 실행 절차

### 1. 작업본 준비

Windows 프로젝트 루트에서 실행한다. ZIP은 현재 작업 트리에서 만들므로 GitHub에 아직 올라가지 않은 학습 코드와 JSONL 변경도 포함한다.

```powershell
tar.exe -a -cf outputs/colab-workspace.zip --exclude=__pycache__ requirements.txt schema_generator training
wsl -d Ubuntu
```

모델 가중치와 Windows 가상환경은 ZIP에 넣지 않는다. WSL 터미널에서는 같은 프로젝트 디렉터리에서 아래를 실행한다.

```bash
colab --auth adc status -s schema-train
colab --auth adc upload -s schema-train outputs/colab-workspace.zip /content/colab-workspace.zip
colab --auth adc ssh -s schema-train -i ~/.ssh/id_ed25519_colab
```

세션이 만료됐다면 `colab --auth adc sessions`로 먼저 확인한다. 새 GPU 요청이 필요할 때는 `colab --auth adc new -s schema-train --gpu T4`를 사용한다. 새 요청은 컴퓨팅 단위를 사용할 수 있다. [Colab CLI 세션 안내](https://github.com/googlecolab/google-colab-cli#session-management)

`Already-active SSH session`이 나오면 이미 연결된 SSH 셸에서 작업을 이어간다. 상태 및 파일 전송 명령은 WSL에서 별도로 실행할 수 있다.

### 2. 원격 환경 확인

이하 명령은 Colab SSH 셸에서 실행한다. 새 작업 디렉터리에 풀어서 이전 세션 작업본과 파일이 섞이지 않도록 한다.

```bash
WORK_DIR=$(mktemp -d /content/schema-data-gen.XXXXXX)
unzip -q /content/colab-workspace.zip -d "$WORK_DIR"
cd "$WORK_DIR"
nvidia-smi -L
uv venv --seed --python "$(command -v python)" .venv-train
source .venv-train/bin/activate
.venv-train/bin/python -m pip install -r training/requirements.txt
python -m pip check
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
wc -l training/train/values.jsonl training/test/values.jsonl
```

학습 패키지는 기본 런타임의 Gradio와 Diffusers가 사용하는 Hugging Face Hub 버전에 영향을 주지 않도록 별도 가상환경에 설치한다. `uv venv --seed`는 기본 Python의 `ensurepip`가 실패하는 이미지에서도 pip를 준비한다. 설치 명령에는 가상환경의 Python 경로를 명시해 런타임의 전역 uv 설정에 영향받지 않게 한다. SSH 셸을 다시 열면 작업 디렉터리로 이동한 뒤 `source .venv-train/bin/activate`를 실행한다.

EXAONE 원본은 Colab 세션 내에서 한 번만 내려받아 같은 세션의 여러 작업에 재사용한다. 현재 데이터는 학습 1,244건과 평가 436건이다.

```bash
python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="LGAI-EXAONE/EXAONE-4.0-1.2B",
    local_dir="/content/models/exaone-base",
    allow_patterns=["*.json", "*.safetensors", "*.model", "*.jinja"],
)
PY
```

### 3. CUDA 학습

T4에서는 FP32 LoRA로 실행한다. 2스텝으로 확인한 뒤 전체 학습을 시작한다. 배치 3에서 415스텝은 현재 학습 데이터 1,244건을 한 바퀴 사용한다.

```bash
RUN_DIR=$(mktemp -d /content/schema-runs.XXXXXX)
python training/train.py --base /content/models/exaone-base --device cuda \
  --batch-size 3 --steps 2 --out "$RUN_DIR/smoke"
python training/train.py --base /content/models/exaone-base --device cuda \
  --batch-size 3 --steps 415 --out "$RUN_DIR/exaone-record-role"
```

결합 모델을 비교할 때는 같은 스텝으로 실행한다. 마지막 블록을 직접 학습하고 앞 블록에는 LoRA를 적용한다.

```bash
python training/train.py --base /content/models/exaone-base --device cuda \
  --batch-size 3 --steps 415 --last-blocks 1 --with-lora --out "$RUN_DIR/exaone-record-role-hybrid"
```

### 4. 결과 회수

아래 예시는 LoRA 결과를 내려받는다. 결합 모델을 학습했다면 경로의 폴더명을 `exaone-record-role-hybrid`로 바꾼다.

```bash
python -m zipfile -c /content/exaone-record-role.zip "$RUN_DIR/exaone-record-role"
exit
```

WSL 터미널의 프로젝트 루트에서 회수한다.

```bash
colab --auth adc download -s schema-train /content/exaone-record-role.zip outputs/exaone-record-role.zip
python3 -m zipfile -l outputs/exaone-record-role.zip
```

LoRA 결과에는 `adapter_model.safetensors`, `adapter_config.json`, `metrics.json`이 있어야 한다. 결합 결과에는 `updated-blocks.safetensors`도 필요하다. 현재 코드는 학습 루프가 끝난 뒤 가중치를 저장하므로 중간에 런타임이 종료되면 이어서 학습할 수 없다. 작업이 끝나고 로컬 ZIP을 확인한 뒤 세션을 종료할 때는 `colab --auth adc stop -s schema-train`을 사용한다.
