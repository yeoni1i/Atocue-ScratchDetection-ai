from pathlib import Path

import json
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

CONFIG_PATH = Path(
    "models/scratch_binary_config.json"
)

DATA_PATH = Path("data/processed/features_dataset.csv")

KERAS_MODEL_PATH = Path(
    "models/scratch_binary_model.keras"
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

RANDOM_STATE = 42
TEST_SIZE = 1 / 3
THRESHOLD = 0.5


def load_dataset() -> pd.DataFrame:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"데이터가 없습니다: {DATA_PATH}\n"
            "먼저 python src/preprocess.py를 실행하세요."
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = {
        "label",
        "source_file",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"필수 컬럼이 없습니다: {sorted(missing_columns)}"
        )

    return df


def convert_binary_label(
    df: pd.DataFrame,
) -> pd.DataFrame:
    converted_df = df.copy()

    # 공백과 대소문자 차이로 라벨이 잘못 읽히는 것을 방지한다.
    converted_df["label"] = (
        converted_df["label"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    print("\n원본 라벨 종류")
    print(converted_df["label"].value_counts())

    converted_df["binary_label"] = (
        converted_df["label"] == "scratch"
    ).astype(np.float32)

    return converted_df


def split_dataset(
    df: pd.DataFrame,
    
):
    metadata_columns = [
        "label",
        "binary_label",
        "source_file",
        "window_number",
        "window_start",
        "window_end",
    ]

    feature_columns = [
        column
        for column in df.columns
        if column not in metadata_columns
    ]

    X = df[feature_columns].astype(np.float32)
    y = df["binary_label"].astype(np.float32)
    groups = df["source_file"]

    # stratify=y를 사용하여 train/test 모두에
    # non_scratch와 scratch가 비슷한 비율로 들어가게 한다.
    (
        X_train,
        X_test,
        y_train,
        y_test,
        train_groups,
        test_groups,
    ) = train_test_split(
        X,
        y,
        groups,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

#Python 실제 특징 순서 출력
    print("\n모델 입력 특징 순서")
    for index, column in enumerate(feature_columns):
        print(index, column)

    print(f"\n특징 개수: {len(feature_columns)}")


    return (
        X,
        y,
        X_train,
        X_test,
        y_train,
        y_test,
        train_groups,
        test_groups,
        feature_columns,
    )


def print_split_summary(
    y,
    y_train,
    y_test,
    train_groups,
    test_groups,
):
    print("\n" + "=" * 60)
    print("TensorFlow 이진 분류 데이터 분할 결과")

    print("\n전체 라벨 분포")
    print(
        y.map(
            {
                0.0: "non_scratch",
                1.0: "scratch",
            }
        ).value_counts()
    )

    print(
        f"\n학습 데이터: {len(y_train)}개 윈도우, "
        f"{train_groups.nunique()}개 원본 파일 포함"
    )

    print("\n학습 라벨 분포")
    print(
        y_train.map(
            {
                0.0: "non_scratch",
                1.0: "scratch",
            }
        ).value_counts()
    )

    print(
        f"\n테스트 데이터: {len(y_test)}개 윈도우, "
        f"{test_groups.nunique()}개 원본 파일 포함"
    )

    print("\n테스트 라벨 분포")
    print(
        y_test.map(
            {
                0.0: "non_scratch",
                1.0: "scratch",
            }
        ).value_counts()
    )

    print("=" * 60)


def normalize_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
):
    scaler = StandardScaler()

    # scaler는 반드시 학습 데이터로만 fit한다.
    X_train_scaled = scaler.fit_transform(
        X_train
    ).astype(np.float32)

    X_test_scaled = scaler.transform(
        X_test
    ).astype(np.float32)

    return (
        X_train_scaled,
        X_test_scaled,
        scaler,
    )


def build_model(
    input_size: int,
) -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(
                shape=(input_size,)
            ),

            tf.keras.layers.Dense(
                32,
                activation="relu",
            ),

            tf.keras.layers.Dropout(0.2),

            tf.keras.layers.Dense(
                16,
                activation="relu",
            ),

            tf.keras.layers.Dense(
                1,
                activation="sigmoid",
            ),
        ]
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(
                name="precision"
            ),
            tf.keras.metrics.Recall(
                name="recall"
            ),
        ],
    )

    return model


def calculate_class_weight(
    y_train: pd.Series,
) -> dict[int, float]:
    y_train_int = (
        y_train
        .astype(int)
        .to_numpy()
    )

    classes = np.unique(y_train_int)

    if len(classes) < 2:
        raise ValueError(
            "학습 데이터에 클래스가 하나만 있습니다. "
            "normal과 scratch 데이터가 모두 필요합니다."
        )

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train_int,
    )

    class_weight = {
        int(label): float(weight)
        for label, weight in zip(
            classes,
            weights,
        )
    }

    print("\nClass weight")
    print(class_weight)

    return class_weight


def train_model(
    model: tf.keras.Model,
    X_train: np.ndarray,
    y_train: pd.Series,
):
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
        )
    ]

    class_weight = calculate_class_weight(
        y_train
    )

    history = model.fit(
        X_train,
        y_train.to_numpy(),
        validation_split=0.2,
        epochs=100,
        batch_size=16,
        class_weight=class_weight,
        callbacks=callbacks,
        verbose=1,
    )

    return history


def evaluate_model(
    model: tf.keras.Model,
    X_test: np.ndarray,
    y_test: pd.Series,
):
    probabilities = model.predict(
        X_test,
        verbose=0,
    ).reshape(-1)

    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    y_true = (
        y_test
        .astype(int)
        .to_numpy()
    )

    accuracy = accuracy_score(
        y_true,
        predictions,
    )

    matrix = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=[
            "actual_non_scratch",
            "actual_scratch",
        ],
        columns=[
            "predicted_non_scratch",
            "predicted_scratch",
        ],
    )

    print("\n" + "=" * 60)
    print("TensorFlow 모델 평가 결과")
    print(f"Threshold: {THRESHOLD:.2f}")
    print(f"Accuracy: {accuracy:.4f}")

    print("\n예측 확률 범위")
    print(
        f"최솟값: {probabilities.min():.4f}, "
        f"평균값: {probabilities.mean():.4f}, "
        f"최댓값: {probabilities.max():.4f}"
    )

    print("\n실제 라벨 개수")
    print(
        pd.Series(y_true)
        .map({
            0: "non_scratch",
            1: "scratch",
        })
        .value_counts()
    )

    print("\n예측 라벨 개수")
    print(
        pd.Series(predictions)
        .map({
            0: "non_scratch",
            1: "scratch",
        })
        .value_counts()
    )

    print("\nConfusion Matrix")
    print(matrix_df)

    print("\nClassification Report")
    print(
        classification_report(
            y_true,
            predictions,
            labels=[0, 1],
            target_names=[
                "non_scratch",
                "scratch",
            ],
            zero_division=0,
        )
    )

    print("=" * 60)


def convert_to_tflite(
    model: tf.keras.Model,
):
    converter = (
        tf.lite.TFLiteConverter
        .from_keras_model(model)
    )

    converter.optimizations = [
        tf.lite.Optimize.DEFAULT
    ]

    tflite_model = converter.convert()

    TFLITE_MODEL_PATH.write_bytes(
        tflite_model
    )

    print(
        f"TFLite 모델 저장 완료: "
        f"{TFLITE_MODEL_PATH}"
    )


def save_files(
    model: tf.keras.Model,
    scaler: StandardScaler,
    feature_columns: list[str],
):
    KERAS_MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Keras 모델 저장
    model.save(
        KERAS_MODEL_PATH
    )

    # Python용 Scaler 저장
    joblib.dump(
        scaler,
        SCALER_PATH,
    )

    # Python용 메타데이터 저장
    metadata = {
        "feature_columns": feature_columns,
        "class_names": {
            0: "non_scratch",
            1: "scratch",
        },
        "threshold": THRESHOLD,
        "sample_rate": 50,
        "window_size": 100,
        "step_size": 50,
    }

    joblib.dump(
        metadata,
        METADATA_PATH,
    )

    # Wear OS 앱에서 사용할 JSON 설정 파일
    config = {
        "feature_columns": feature_columns,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "threshold": THRESHOLD,
        "sample_rate": 50,
        "window_size": 100,
        "step_size": 50,
        "class_names": {
            "0": "non_scratch",
            "1": "scratch",
        },
    }

    CONFIG_PATH.write_text(
        json.dumps(
            config,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        f"Keras 모델 저장 완료: "
        f"{KERAS_MODEL_PATH}"
    )

    print(
        f"Scaler 저장 완료: "
        f"{SCALER_PATH}"
    )

    print(
        f"Metadata 저장 완료: "
        f"{METADATA_PATH}"
    )

    print(
        f"Config JSON 저장 완료: "
        f"{CONFIG_PATH}"
    )


def main():
    np.random.seed(RANDOM_STATE)
    tf.random.set_seed(RANDOM_STATE)

    df = load_dataset()
    df = convert_binary_label(df)

    (
        X,
        y,
        X_train,
        X_test,
        y_train,
        y_test,
        train_groups,
        test_groups,
        feature_columns,
    ) = split_dataset(df)

    print_split_summary(
        y=y,
        y_train=y_train,
        y_test=y_test,
        train_groups=train_groups,
        test_groups=test_groups,
    )

    (
        X_train_scaled,
        X_test_scaled,
        scaler,
    ) = normalize_features(
        X_train=X_train,
        X_test=X_test,
    )

    model = build_model(
        input_size=len(feature_columns)
    )

    model.summary()

    train_model(
        model=model,
        X_train=X_train_scaled,
        y_train=y_train,
    )

    evaluate_model(
        model=model,
        X_test=X_test_scaled,
        y_test=y_test,
    )

    save_files(
        model=model,
        scaler=scaler,
        feature_columns=feature_columns,
    )

    convert_to_tflite(
        model=model,
    )


if __name__ == "__main__":
    main()