# AtoCue Scratch Detection AI

Galaxy Watch의 IMU 센서 데이터를 기반으로 사용자의 **긁음 행동을 실시간으로 감지하기 위한 이진 분류 AI 모델**입니다.

본 모델은 AtoCue 서비스의 Wear OS 애플리케이션에 TensorFlow Lite 형태로 탑재되어 실시간 긁음 감지에 사용됩니다.

## Overview

AtoCue는 Galaxy Watch의 가속도계(Accelerometer)와 자이로스코프(Gyroscope)를 활용하여 손목 움직임을 수집하고, AI 모델을 통해 긁음 행동과 일반 행동을 구분합니다.

전체 추론 파이프라인은 다음과 같습니다.

```text
6-axis IMU Sensor Data
        ↓
50 Hz Sensor Sampling
        ↓
Sliding Window
(2 sec / 100 samples / 1 sec stride)
        ↓
Feature Extraction
        ↓
50 Statistical Features
        ↓
StandardScaler
        ↓
Binary Classification Model
        ↓
TensorFlow Lite
        ↓
Wear OS Real-time Inference
        ↓
Scratch / Non-Scratch
```

## Input Data

Galaxy Watch의 6축 IMU 데이터를 사용합니다.

* Accelerometer: `ax`, `ay`, `az`
* Gyroscope: `gx`, `gy`, `gz`
* Sampling Rate: `50 Hz`
* Window Size: `2 seconds (100 samples)`
* Step Size: `1 second (50 samples)`

2초 동안 수집된 센서 데이터를 하나의 window로 구성하고, 1초 간격의 sliding window 방식으로 지속적으로 분석합니다.

## Classification

학습 데이터는 크게 두 클래스로 구분됩니다.

### Non-Scratch

* Typing
* Phone usage
* Sitting
* Face touching
* Walking

### Scratch

* Arm scratching
* Neck scratching
* Leg scratching

모델의 최종 출력 클래스는 다음과 같습니다.

```text
0 → non_scratch
1 → scratch
```

## Feature Extraction

센서 원본 데이터를 모델에 직접 입력하지 않고 각 window에서 통계적 특징을 추출합니다.

주요 특징은 다음과 같습니다.

* Mean
* Standard deviation
* Minimum
* Maximum
* Range
* Median
* Energy
* Magnitude-based features

가속도 및 자이로스코프 데이터를 기반으로 총 **50개의 feature**를 생성합니다.

## Preprocessing

학습 과정에서 `StandardScaler`를 사용하여 feature를 표준화합니다.

학습 시 생성된 `mean`과 `scale` 값은 설정 파일에 저장하며, Wear OS에서도 동일한 값을 사용하여 실시간 센서 feature를 정규화합니다.

이를 통해 학습 환경과 실제 워치 추론 환경에서 동일한 preprocessing pipeline을 유지합니다.

## TensorFlow Lite

학습된 모델은 모바일 및 임베디드 환경에서 실시간 추론할 수 있도록 TensorFlow Lite 형식으로 변환합니다.

```text
Trained Binary Model
        ↓
TensorFlow Lite Conversion
        ↓
.tflite
        ↓
Wear OS Application
```

Wear OS 애플리케이션은 `.tflite` 모델을 로드하고 센서에서 생성된 feature를 입력하여 실시간으로 긁음 확률을 계산합니다.

설정 파일에는 모델 추론에 필요한 정보가 포함됩니다.

```json
{
  "threshold": "classification threshold",
  "sample_rate": 50,
  "window_size": 100,
  "step_size": 50,
  "class_names": {
    "0": "non_scratch",
    "1": "scratch"
  }
}
```

## Scratch Intensity

AI 모델은 **긁음 여부(Scratch / Non-Scratch)**를 판별합니다.

긁음으로 판별된 이후의 긁음 강도는 AI classification과 별도로 동적 가속도 기반 로직을 통해 계산합니다.

```text
TFLite Model
    ↓
Scratch Detection
    ↓
Dynamic Acceleration Analysis
    ↓
Scratch Intensity
```

이를 통해 긁음 여부와 긁음 강도를 각각 독립적인 방식으로 처리합니다.
```

## File Description

| File                 | Description                       |
| -------------------- | --------------------------------- |
| `preprocess.py`      | IMU 센서 데이터 전처리 및 feature 생성       |
| `train_binary.py`    | Scratch / Non-Scratch 이진 분류 모델 학습 |
| `train_tflite.py`    | TensorFlow Lite 모델 생성 및 변환        |
| `predict_binary.py`  | 학습 모델 추론 테스트                      |
| `predict_tflite.py`  | TFLite 모델 추론 검증                   |
| `export_scaler.py`   | 학습 시 사용한 scaler 정보 export         |
| `make_dummy_data.py` | 테스트용 센서 데이터 생성                    |


## Deployment

생성된 TensorFlow Lite 모델은 AtoCue Wear OS 애플리케이션에 포함되어 Galaxy Watch에서 직접 추론을 수행합니다.

따라서 센서 데이터 전체를 서버로 전송하여 AI 추론하는 방식이 아니라, **워치에서 IMU 데이터를 수집하고 모델 추론을 수행하는 on-device inference 구조**를 사용합니다.

```text
Galaxy Watch
 ├─ IMU Sensor Collection
 ├─ Sliding Window
 ├─ Feature Extraction
 ├─ Standardization
 ├─ TFLite Inference
 └─ Scratch Detection
```

## AtoCue

본 AI 모델은 AtoCue의 Wear OS 기반 실시간 긁음 감지 기능을 위해 개발되었습니다.
