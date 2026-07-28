from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import GroupShuffleSplit


DATA_PATH = Path("data/processed/features_dataset.csv")
MODEL_PATH = Path("models/scratch_binary_classifier.pkl")

RANDOM_STATE = 42
TEST_SIZE = 1 / 3


def load_dataset() -> pd.DataFrame:
    """전처리된 특징 데이터셋을 불러온다."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"전처리 데이터가 없습니다: {DATA_PATH}\n"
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
            "필수 컬럼이 없습니다: "
            f"{sorted(missing_columns)}"
        )

    return df


def convert_to_binary_label(df: pd.DataFrame) -> pd.DataFrame:
    """
    기존 3분류 라벨을 이진 분류 라벨로 변환한다.

    scratch -> 1
    walk, head_touch -> 0
    """

    converted_df = df.copy()

    converted_df["binary_label"] = (
        converted_df["label"] == "scratch"
    ).astype(int)

    return converted_df


def split_dataset(
    df: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.Series,
    pd.Series,
]:
    """원본 CSV 파일 단위로 학습/테스트 데이터를 분리한다."""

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

    X = df[feature_columns]
    y = df["binary_label"]
    groups = df["source_file"]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    train_indices, test_indices = next(
        splitter.split(
            X,
            y,
            groups=groups,
        )
    )

    X_train = X.iloc[train_indices]
    X_test = X.iloc[test_indices]

    y_train = y.iloc[train_indices]
    y_test = y.iloc[test_indices]

    train_groups = groups.iloc[train_indices]
    test_groups = groups.iloc[test_indices]

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        train_groups,
        test_groups,
    )


def print_split_summary(
    y_train: pd.Series,
    y_test: pd.Series,
    train_groups: pd.Series,
    test_groups: pd.Series,
) -> None:
    """학습/테스트 데이터 분할 결과를 출력한다."""

    label_names = {
        0: "non_scratch",
        1: "scratch",
    }

    train_distribution = (
        y_train.map(label_names)
        .value_counts()
    )

    test_distribution = (
        y_test.map(label_names)
        .value_counts()
    )

    print("=" * 60)
    print("이진 분류 데이터 분할 결과")

    print(
        f"\n학습 데이터: {len(y_train)}개 윈도우, "
        f"{train_groups.nunique()}개 파일"
    )

    for filename in sorted(train_groups.unique()):
        print(f"  - {filename}")

    print("\n학습 라벨 분포")
    print(train_distribution)

    print(
        f"\n테스트 데이터: {len(y_test)}개 윈도우, "
        f"{test_groups.nunique()}개 파일"
    )

    for filename in sorted(test_groups.unique()):
        print(f"  - {filename}")

    print("\n테스트 라벨 분포")
    print(test_distribution)

    print("=" * 60)


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> RandomForestClassifier:
    """이진 분류 Random Forest 모델을 학습한다."""

    model = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
    )

    return model


def evaluate_model(
    model: RandomForestClassifier,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """테스트 데이터로 모델을 평가한다."""

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    matrix = confusion_matrix(
        y_test,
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
    print("이진 분류 모델 평가 결과")
    print(f"Accuracy: {accuracy:.4f}")

    print("\nConfusion Matrix")
    print(matrix_df)

    print("\nClassification Report")
    print(
        classification_report(
            y_test,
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


def print_feature_importance(
    model: RandomForestClassifier,
    feature_columns: list[str],
) -> None:
    """중요도가 높은 특징을 출력한다."""

    importance_df = pd.DataFrame(
        {
            "feature": feature_columns,
            "importance": model.feature_importances_,
        }
    )

    importance_df = importance_df.sort_values(
        by="importance",
        ascending=False,
    )

    print("\n상위 Feature Importance")
    print(
        importance_df.head(15).to_string(
            index=False,
        )
    )


def save_model(
    model: RandomForestClassifier,
    feature_columns: list[str],
) -> None:
    """학습된 모델과 메타데이터를 저장한다."""

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_package = {
        "model": model,
        "feature_columns": feature_columns,
        "class_names": {
            0: "non_scratch",
            1: "scratch",
        },
        "scratch_class": 1,
        "model_type": "binary_classification",
        "sample_rate": 50,
        "window_size": 100,
        "step_size": 50,
    }

    joblib.dump(
        model_package,
        MODEL_PATH,
    )

    print(f"\n모델 저장 완료: {MODEL_PATH}")


def main() -> None:
    df = load_dataset()

    df = convert_to_binary_label(df)

    (
        X_train,
        X_test,
        y_train,
        y_test,
        train_groups,
        test_groups,
    ) = split_dataset(df)

    print_split_summary(
        y_train=y_train,
        y_test=y_test,
        train_groups=train_groups,
        test_groups=test_groups,
    )

    model = train_model(
        X_train=X_train,
        y_train=y_train,
    )

    evaluate_model(
        model=model,
        X_test=X_test,
        y_test=y_test,
    )

    feature_columns = X_train.columns.tolist()

    print_feature_importance(
        model=model,
        feature_columns=feature_columns,
    )

    save_model(
        model=model,
        feature_columns=feature_columns,
    )


if __name__ == "__main__":
    main()