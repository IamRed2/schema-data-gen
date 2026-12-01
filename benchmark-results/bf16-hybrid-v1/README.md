# BF16과 LoRA·마지막 블록 결합 학습

EXAONE 4.0 1.2B, Intel Arc XPU, 시드 42, 학습 순서와 24스텝을 고정했다. FP32 LoRA와 BF16 LoRA는 같은 `q_proj`·`v_proj` rank 8과 학습률 3e-4를 사용했다. 결합 방식은 앞 29개 블록의 LoRA에 같은 학습률을 적용하고 마지막 블록은 직접 1e-5로 학습했다.

| 구성 | 학습 루프 | 학습 중 할당 최고치 | 평가 토큰 손실 | 학습 파라미터 |
|---|---:|---:|---:|---:|
| FP32 LoRA | 54.27초 | 6.44GB | 1.3894 | 1,597,440 |
| BF16 LoRA | 59.64초 | 3.66GB | 1.3919 | 1,597,440 |
| BF16 LoRA + 마지막 블록 | 56.77초 | 4.12GB | 1.3337 | 37,200,000 |

초기 BF16 자동 혼합 정밀도 실행은 고정 가중치의 FP32 원본과 BF16 연산 복사본이 겹쳐 XPU 메모리 오류가 발생했다. 본 측정은 고정 가중치를 BF16으로 보관하고, 학습 가중치와 AdamW 업데이트는 FP32로 유지한 재실행이다. 평가 70건의 손실은 모두 FP32에서 계산했다. GPU 동기화를 포함한 학습 루프 시간과 PyTorch 할당 메모리를 측정했다. 모델 로딩, 평가 시간, 드라이버가 예약한 메모리는 포함하지 않았다.

이 노트북에서는 BF16 LoRA로 할당 최고치가 약 43% 줄었고, 학습 루프는 약 10% 길었다. 각 구성은 시드 하나로 한 번 실행했다.

## 실제 생성

동일한 CPU FP32 그리디 디코딩으로 이전 실험의 6개 한·영 요청을 평가했다. FP32 LoRA는 재학습 가중치 파일이 이전과 바이트 단위로 동일해 생성 결과를 재사용했다. 결합 모델은 마지막 블록 가중치를 원본에 적용한 뒤 LoRA를 불러왔다. 두 파일에 마지막 블록 가중치와 앞 블록 LoRA가 각각 들어 있는 것을 검증했다.

세 구성 모두 6/6건이 JSON 문자열이었다. 요청한 사실과 역할을 보존한 기준에서는 각각 3/6건이었다. BF16 LoRA의 영어 심사 결과 안내는 날짜와 발표 의미를 담았으나 표현이 어색했다. 결합 학습은 한국어 지원금 마감일 혼동을 해결했지만, 한국어 수리 안내에서 원래 예상 기간을 이미 걸린 시간으로 썼고 영어 수리 안내에서 추가 2일을 전체 7일로 바꿨다.

결합 체크포인트는 약 148.8MB로 마지막 블록과 LoRA 두 파일로 저장했다. 이 비교는 양자화 전 체크포인트 결과다. [학습 측정값과 출력 원문](results.json)

```powershell
. .training/xpu-venv/Scripts/Activate.ps1
py training/train.py --base .training/exaone-base --device xpu --steps 24 --precision bf16 --out .training/exaone-lora-bf16-v1
py training/train.py --base .training/exaone-base --device xpu --steps 24 --out .training/exaone-lora-fp32-controlled-v1
py training/train.py --base .training/exaone-base --device xpu --steps 24 --precision bf16 --last-blocks 1 --with-lora --out .training/exaone-hybrid-smoke-v1
py benchmark-results/bf16-hybrid-v1/run.py
```
