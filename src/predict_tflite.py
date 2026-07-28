import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from preprocess import (
    STEP_SIZE,
    WINDOW_SIZE,
    extract_window_features,
    validate_dataframe,
)


TFLITE_MODEL_PATH = Path(
    "models/scratch_binary_model.tflite"
)

SCALER_PATH = Path(
    "models/scratch_binary_scaler.pkl"
)

METADATA_PATH = Path(
    "models/scratch_binary_metadata.pkl"
)


def load_files():
    """TFLite 모델, 정규화 도구, 메타데이터를 불러온다."""

    required_files = [
        TFLITE_MODEL_PATH,
        SCALER_PATH,
        METADATA_PATH,
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(
                f"필요한 파일이 없습니다: {file_path}\n"
                "먼저 python src/train_tflite.py를 실행하세요."
            )

    scaler = joblib.load(SCALER_PATH)
    metadata = joblib.load(METADATA_PATH)

    interpreter = tf.lite.Interpreter(
        model_path=str(TFLITE_MODEL_PATH)
    )

    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    return (
        interpreter,
        input_details,
        output_details,
        scaler,
        metadata,
    )


def preprocess_csv(
    csv_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """CSV를 2초 윈도우로 나누고 특징값을 추출한다."""

    if not csv_path.exists():
        raise FileNotFoundError(
            f"CSV 파일이 없습니다: {csv_path}"
        )

    df = pd.read_csv(csv_path)

    if "label" not in df.columns:
        df["label"] = "unknown"

    validate_dataframe(
        df=df,
        file_path=csv_path,
    )

    feature_rows = []

    window_number = 0

    for start_index in range(
        0,
        len(df) - WINDOW_SIZE + 1,
        STEP_SIZE,
    ):
        end_index = start_index + WINDOW_SIZE

        window = df.iloc[
            start_index:end_index
        ].copy()

        features = extract_window_features(
            window=window,
            source_file=csv_path.name,
            window_number=window_number,
        )

        feature_rows.append(features)
        window_number += 1

    if not feature_rows:
        raise ValueError(
            f"센서 데이터가 너무 짧습니다.\n"
            f"최소 {WINDOW_SIZE}개 행이 필요하지만 "
            f"{len(df)}개만 있습니다."
        )

    features_df = pd.DataFrame(feature_rows)

    time_df = features_df[
        [
            "window_number",
            "window_start",
            "window_end",
        ]
    ].copy()

    return features_df, time_df


def predict_tflite(
    interpreter,
    input_details,
    output_details,
    X: np.ndarray,
) -> np.ndarray:
    """각 윈도우를 TFLite 모델에 넣어 긁음 확률을 계산한다."""

    probabilities = []

    input_index = input_details[0]["index"]
    output_index = output_details[0]["index"]

    expected_shape = input_details[0]["shape"]

    print("\nTFLite 모델 정보")
    print(f"입력 형태: {expected_shape}")
    print(f"입력 자료형: {input_details[0]['dtype']}")
    print(f"출력 형태: {output_details[0]['shape']}")
    print(f"출력 자료형: {output_details[0]['dtype']}")

    for row in X:
        model_input = row.reshape(1, -1).astype(
            input_details[0]["dtype"]
        )

        interpreter.set_tensor(
            input_index,
            model_input,
        )

        interpreter.invoke()

        model_output = interpreter.get_tensor(
            output_index
        )

        probability = float(
            model_output.reshape(-1)[0]
        )

        probabilities.append(probability)

    return np.array(probabilities)


def predict_file(
    csv_path: Path,
    threshold: float | None,
):
    (
        interpreter,
        input_details,
        output_details,
        scaler,
        metadata,
    ) = load_files()

    feature_columns = metadata["feature_columns"]

    if threshold is None:
        threshold = float(
            metadata.get("threshold", 0.5)
        )

    features_df, time_df = preprocess_csv(
        csv_path
    )

    missing_features = [
        column
        for column in feature_columns
        if column not in features_df.columns
    ]

    if missing_features:
        raise ValueError(
            "예측에 필요한 특징이 없습니다: "
            f"{missing_features}"
        )

    X = features_df[
        feature_columns
    ].astype(np.float32)

    X_scaled = scaler.transform(X).astype(
        np.float32
    )

    probabilities = predict_tflite(
        interpreter=interpreter,
        input_details=input_details,
        output_details=output_details,
        X=X_scaled,
    )

    predictions = (
        probabilities >= threshold
    ).astype(int)

    result_df = time_df.copy()

    result_df["scratch_probability"] = (
        probabilities
    )

    result_df["prediction"] = [
        "scratch"
        if prediction == 1
        else "non_scratch"
        for prediction in predictions
    ]

    total_windows = len(predictions)
    scratch_count = int(predictions.sum())

    scratch_ratio = (
        scratch_count / total_windows
        if total_windows > 0
        else 0
    )

    average_probability = float(
        probabilities.mean()
    )

    print("\n" + "=" * 70)
    print("TFLite 예측 결과")
    print(f"파일: {csv_path}")
    print(f"판정 임계값: {threshold:.2f}")
    print(f"전체 윈도우: {total_windows}개")
    print(f"긁음 윈도우: {scratch_count}개")
    print(f"긁음 비율: {scratch_ratio:.1%}")
    print(
        f"평균 긁음 확률: "
        f"{average_probability:.4f}"
    )

    if scratch_count > 0:
        print("최종 판정: 긁음 감지")
    else:
        print("최종 판정: 긁음 감지 안 됨")

    print("\n윈도우별 예측")

    print(
        result_df.to_string(
            index=False,
            formatters={
                "scratch_probability": (
                    lambda value: f"{value:.4f}"
                ),
            },
        )
    )

    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "TFLite 긁음 이진 분류 모델 테스트"
        )
    )

    parser.add_argument(
        "csv_path",
        type=Path,
        help="예측할 센서 CSV 파일 경로",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help=(
            "긁음 판정 확률 기준. "
            "생략하면 학습 시 저장된 임계값 사용"
        ),
    )

    args = parser.parse_args()

    if (
        args.threshold is not None
        and not 0 <= args.threshold <= 1
    ):
        raise ValueError(
            "threshold는 0과 1 사이여야 합니다."
        )

    predict_file(
        csv_path=args.csv_path,
        threshold=args.threshold,
    )


if __name__ == "__main__":
    main()