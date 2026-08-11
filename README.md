<div align="center">

# Fake Text Detection — LLM Fine-tuning Pipeline

**LLM 생성 텍스트(fake) vs 사람이 작성한 텍스트(real) 판별을 위한 파인튜닝 파이프라인**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-LoRA-yellow)](https://huggingface.co/docs/transformers)
[![Accelerate](https://img.shields.io/badge/Accelerate-distributed%20training-blue)](https://huggingface.co/docs/accelerate)
[![License](https://img.shields.io/badge/base%20model-Apache--2.0-green)](https://huggingface.co/Qwen/Qwen3-1.7B)

**국립한밭대학교 SW중심대학 AI/SW 경진대회(소중대) 2025**
Private Leaderboard **1위** (Score 0.9520) · [Kaggle Competition](https://www.kaggle.com/competitions/fake-text-detection-competition/leaderboard) · Team **AiRLab_A**

</div>

---

## Overview

이 저장소는 **LLM 파인튜닝 기반 분류 모델의 학습·추론 파이프라인**에 초점을 맞춰 구성되어 있습니다. 대회 데이터셋은 규정상 별도로 공개하지 않습니다.

| | |
|---|---|
| **과제** | 텍스트가 사람이 작성했는지(real), LLM이 생성했는지(fake) 판별하는 이진 분류 |
| **팀 구성** | 4인 팀, 본인은 모델 파인튜닝 파이프라인의 학습·추론·안정성 설계 담당 |
| **베이스 모델** | [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) (Apache-2.0) |
| **결과** | Kaggle Private Leaderboard 1위 (0.9520) |

## Table of Contents

1. [모델 & 학습 전략](#1-모델--학습-전략)
2. [운영 안정성 설계](#2-운영-안정성-설계)
3. [추론 출력 인터페이스](#3-추론-출력-인터페이스)
4. [실행 방법](#4-실행-방법)
5. [기술 스택](#5-기술-스택)
6. [라이선스](#6-라이선스)

---

## 1. 모델 & 학습 전략

- **베이스 모델**: [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), `AutoModelForSequenceClassification`으로 시퀀스 분류 헤드 부착
- **파라미터 효율적 파인튜닝 (LoRA)**: 전체 파라미터가 아닌 `q/k/v/o_proj`, `gate/up/down_proj`에만 저랭크 어댑터(`r=16, alpha=32`)를 학습시켜, 제한된 GPU 자원으로도 LLM을 분류기로 파인튜닝
- **분산/혼합정밀 학습**: HuggingFace `Accelerate`로 학습 루프를 감싸 멀티 프로세스 · `fp16` 환경에서 일관되게 동작하도록 구성
- **재현성**: 고정 시드(`torch.manual_seed`, `cuda.manual_seed_all`) + `stratify` 옵션으로 클래스 비율을 유지한 train/val 분리

## 2. 운영 안정성 설계

모델 성능 자체보다 **학습이 중간에 죽지 않고, 실패해도 복구 가능하게 만드는 것**에 초점을 두고 설계했습니다. 실제로 학습 도중 loss가 NaN으로 발산하는 문제를 겪은 뒤, 원인을 분석해 아래 안전장치들을 단계적으로 추가해 학습을 안정화했습니다.

| 항목 | 구현 내용 |
|---|---|
| NaN 감지 | 매 배치마다 loss의 NaN 여부를 검사해 오염된 배치를 학습에서 제외 |
| NaN 가중치 복구 | 학습 시작 전 LoRA 파라미터의 NaN 여부를 점검하고, 발견 시 `xavier_normal_` / `zeros_`로 재초기화 |
| Gradient Clipping | `max_grad_norm=1.0` 기준으로 gradient explosion 방지 |
| 조기 종료 & 적응형 학습률 | validation loss 기준 `patience=3` early stopping, NaN 발생 시 학습률을 절반으로 감쇠 후 재시도 |
| 체크포인트 관리 | epoch별 best 모델을 `checkpoint/`에 저장하고, 최종 추론은 마지막 epoch가 아닌 검증된 best checkpoint를 명시적으로 로드해서 실행 |
| 장애 시 fallback | best checkpoint가 없는 예외 상황에서도 마지막 모델 상태로 추론이 끊기지 않도록 fallback 경로 분리 |

## 3. 추론 출력 인터페이스

최종 추론은 단순 label(0/1)뿐 아니라 **클래스 확률(`prob_1`, softmax 기반 fake 확률)**도 함께 산출하도록 구성했습니다. 다운스트림에서 모델의 확신도에 따라 후속 처리를 다르게 가져갈 수 있도록 만든 인터페이스입니다.

```python
pred_labels, pred_probs_1 = predict(model, test_loader, accelerator)
# sub_df columns: id, label, prob_1
```

## 4. 실행 방법

```bash
pip install torch transformers peft accelerate scikit-learn pandas tqdm

# model.py 안의 train_csv, test_csv 경로를 실제 경로로 수정 후 실행
accelerate launch model.py
```

## 5. 기술 스택

`Python` · `PyTorch` · `HuggingFace Transformers` · `PEFT (LoRA)` · `Accelerate` · `scikit-learn` · `pandas`

## 6. 라이선스

베이스 모델 [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B)는 Apache-2.0 라이선스를 따릅니다.
