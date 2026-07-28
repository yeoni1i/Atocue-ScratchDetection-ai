import argparse
from pathlib import Path

import joblib
import pandas as pd

from preprocess import (
    STEP_SIZE,
    WINDOW_SIZE,
    extract_window_features,
    validate_dataframe,
)


MODEL_PATH = Path(
    "models/scratch_binary_classifier.pkl"
)


def load_model_package() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"모델 파일이 없습니다: {MODEL_PATH}\n"
            "먼저 python src/train_binary.py를 실행하세요."
        )

    return joblib.load(MODEL_PATH)


def preprocess_for_prediction(
    csv_path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:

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
            "예측 가능한 윈도우가 없습니다."
        )

    features_df = pd.DataFrame(feature_rows)

    time_info = features_df[
        [
            "window_number",
            "window_start",
            "window_end",
        ]
    ].copy()

    return features_df, time_info


def predict_file(
    csv_path: Path,
    threshold: float,
) -> None:
    model_package = load_model_package()

    model = model_package["model"]
    feature_columns = model_package["feature_columns"]

    features_df, time_info = (
        preprocess_for_prediction(csv_path)
    )

    X = features_df[feature_columns]

    scratch_probabilities = (
        model.predict_proba(X)[:, 1]
    )

    predictions = (
        scratch_probabilities >= threshold
    ).astype(int)

    result_df = time_info.copy()
    result_df["scratch_probability"] = (
        scratch_probabilities
    )
    result_df["prediction"] = [
        "scratch" if value == 1 else "non_scratch"
        for value in predictions
    ]

    scratch_count = int(predictions.sum())
    total_windows = len(predictions)

    scratch_ratio = (
        scratch_count / total_windows
    )

    print("\n" + "=" * 65)
    print(f"예측 파일: {csv_path}")
    print(f"판정 임계값: {threshold:.2f}")
    print(f"전체 윈도우: {total_windows}개")
    print(f"긁음 윈도우: {scratch_count}개")
    print(f"긁음 비율: {scratch_ratio:.1%}")

    if scratch_count > 0:
        print("\n최종 결과: 긁음 감지")
    else:
        print("\n최종 결과: 긁음 감지 안 됨")

    print("\n윈도우별 결과")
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

    print("=" * 65)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="긁음 이진 분류 예측"
    )

    parser.add_argument(
        "csv_path",
        type=Path,
        help="예측할 CSV 파일 경로",
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.8,
        help="긁음 판정 확률 기준, 기본값 0.8",
    )

    args = parser.parse_args()

    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError(
            "threshold는 0과 1 사이여야 합니다."
        )

    predict_file(
        csv_path=args.csv_path,
        threshold=args.threshold,
    )


if __name__ == "__main__":
    main()