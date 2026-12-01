# EXAONE 마지막 블록 직접 미세조정

Intel Arc XPU에서 EXAONE 4.0 1.2B의 30개 Transformer 블록 중 마지막 하나의 원본 가중치를 직접 학습했다. 임베딩, 출력 헤드와 앞 29개 블록은 고정했다. 비교용 LoRA는 기존 q_proj·v_proj, rank 8 설정이다. 두 실행의 FP32 정밀도, 시드 42, 데이터 순서, 학습 스텝 24개를 동일하게 뒀다. 학습률은 직접 조정 1e-5, LoRA 3e-4였다.

| 학습 방식 | 학습 파라미터 | 시간 | 평가 토큰 손실 | 가중치 파일 |
|---|---:|---:|---:|---:|
| 마지막 블록 직접 학습 | 35,655,808 | 35.64초 | 2.094 | 142.6 MB |
| LoRA | 1,597,440 | 57.75초 | 1.389 | 6.4 MB |

한 번의 실행에서 GPU 동기화를 포함한 학습 루프만 측정했다. 로딩·저장·평가 시간은 제외했다. 평가 토큰 손실은 같은 70건과 같은 EXAONE 토크나이저에서 계산했다. 직접 학습은 가중치 수정량이 큰 대신, 앞 29개 블록의 역전파가 필요 없어서 이번 실행에서는 루프가 빨랐다.

한국어·영어의 지원금 일정과 수리 안내 6건을 그리디 디코딩으로 확인했다. XPU의 Transformers 생성에서 메모리 오류가 발생해 세 구성 모두 CPU FP32로 동일하게 실행했다. GGUF 양자화나 JSON 문법 제약은 적용하지 않았다.

| 구성 | JSON 문자열 | 필요한 사실과 역할 일치 |
|---|---:|---:|
| 미학습 EXAONE | 0/6 | 0/6 |
| 마지막 블록 직접 학습 | 4/6 | 0/6 |
| LoRA | 6/6 | 3/6 |

직접 학습 체크포인트에 실제로 바뀐 가중치가 있는지 확인했다. 다만 수리 안내에 인쇄물 이름을 쓰는 등 입력 문맥을 반영하지 못했다. LoRA도 제출일과 마감일을 서로 다른 날짜로 쓴 사례가 있었다. 이 결과는 학습률이 각각 다른 24스텝 단일 시드 실험이다. [생성 원문과 측정값](results.json)

```powershell
. .training/xpu-venv/Scripts/Activate.ps1
py training/train.py --base .training/exaone-base --device xpu --steps 24 --last-blocks 1 --out .training/exaone-tail-smoke-v1
py training/train.py --base .training/exaone-base --device xpu --steps 24 --out .training/exaone-lora-smoke-v1
py benchmark-results/last-block-ft-v1/run.py
```
