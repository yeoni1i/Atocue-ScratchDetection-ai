from pathlib import Path

import numpy as np
import pandas as pd


RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
OUTPUT_PATH = PROCESSED_DIR / "features_dataset.csv"

SAMPLE_RATE = 50
WINDOW_SECONDS = 2
STEP_SECONDS = 1

WINDOW_SIZE = SAMPLE_RATE * WINDOW_SECONDS  # 100행
STEP_SIZE = SAMPLE_RATE * STEP_SECONDS      # 50행

SENSOR_COLUMNS = [
    "acc_x",
    "acc_y",
    "acc_z",
    "gyro_x",
    "gyro_y",
    "gyro_z",
]

REQUIRED_COLUMNS = [
    "timestamp",
    *SENSOR_COLUMNS,
    "label",
]


def validate_dataframe(
    df: pd.DataFrame,
    file_path: Path,
) -> None:
    """CSV 데이터의 필수 컬럼과 값 상태를 검사한다."""

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{file_path.name}에 필수 컬럼이 없습니다: "
            f"{missing_columns}"
        )

    if df.empty:
        raise ValueError(
            f"{file_path.name}의 데이터가 비어 있습니다."
        )

    if len(df) < WINDOW_SIZE:
        raise ValueError(
            f"{file_path.name}의 행 개수가 너무 적습니다. "
            f"최소 {WINDOW_SIZE}행이 필요하지만 "
            f"현재 {len(df)}행입니다."
        )

    if df[SENSOR_COLUMNS].isnull().any().any():
        raise ValueError(
            f"{file_path.name}의 센서 데이터에 "
            f"결측값이 있습니다."
        )

    labels = df["label"].dropna().unique()

    if len(labels) != 1:
        raise ValueError(
            f"{file_path.name}에는 하나의 label만 있어야 합니다. "
            f"현재 label: {labels.tolist()}"
        )


def calculate_energy(values: pd.Series) -> float:
    """
    구간 내 센서값의 평균 제곱값을 계산한다.

    여기서 energy는 물리학적인 에너지라기보다
    신호 변화의 크기를 나타내는 통계적 특징이다.
    """

    array = values.to_numpy(dtype=float)
    return float(np.mean(array ** 2))


def extract_axis_features(
    window: pd.DataFrame,
    sensor_column: str,
) -> dict[str, float]:
    """한 센서축에 대한 통계 특징을 계산한다."""

    values = window[sensor_column]

    minimum = float(values.min())
    maximum = float(values.max())

    return {
        f"{sensor_column}_mean": float(values.mean()),
        f"{sensor_column}_std": float(values.std(ddof=0)),
        f"{sensor_column}_min": minimum,
        f"{sensor_column}_max": maximum,
        f"{sensor_column}_range": maximum - minimum,
        f"{sensor_column}_median": float(values.median()),
        f"{sensor_column}_energy": calculate_energy(values),
    }


def extract_magnitude_features(
    window: pd.DataFrame,
) -> dict[str, float]:
    """
    X, Y, Z축 방향과 관계없이 전체 움직임의 크기를 계산한다.

    워치가 손목에서 조금 돌아가더라도 동작 크기를 비교할 수 있도록
    가속도와 자이로의 벡터 크기를 특징으로 추가한다.
    """

    acc_magnitude = np.sqrt(
        window["acc_x"] ** 2
        + window["acc_y"] ** 2
        + window["acc_z"] ** 2
    )

    gyro_magnitude = np.sqrt(
        window["gyro_x"] ** 2
        + window["gyro_y"] ** 2
        + window["gyro_z"] ** 2
    )

    return {
        "acc_magnitude_mean": float(acc_magnitude.mean()),
        "acc_magnitude_std": float(acc_magnitude.std(ddof=0)),
        "acc_magnitude_max": float(acc_magnitude.max()),
        "acc_magnitude_energy": float(
            np.mean(acc_magnitude.to_numpy() ** 2)
        ),
        "gyro_magnitude_mean": float(gyro_magnitude.mean()),
        "gyro_magnitude_std": float(gyro_magnitude.std(ddof=0)),
        "gyro_magnitude_max": float(gyro_magnitude.max()),
        "gyro_magnitude_energy": float(
            np.mean(gyro_magnitude.to_numpy() ** 2)
        ),
    }


def extract_window_features(
    window: pd.DataFrame,
    source_file: str,
    window_number: int,
    file_label: str,
) -> dict[str, float | int | str]:
    """하나의 2초 구간에서 모든 특징을 추출한다."""

    features: dict[str, float | int | str] = {
        "source_file": source_file,
        "window_number": window_number,
        "window_start": float(window["timestamp"].iloc[0]),
        "window_end": float(window["timestamp"].iloc[-1]),
    }

    for sensor_column in SENSOR_COLUMNS:
        axis_features = extract_axis_features(
            window=window,
            sensor_column=sensor_column,
        )
        features.update(axis_features)

    magnitude_features = extract_magnitude_features(window)
    features.update(magnitude_features)

    # CSV 내부 label 대신 파일명에서 결정한 label 사용
    features["label"] = file_label

    return features


def process_file(
    file_path: Path,
) -> list[dict[str, float | int | str]]:
    """CSV 하나를 슬라이딩 윈도우 단위로 전처리한다."""

    df = pd.read_csv(file_path)

    df = df.rename(
        columns={
            "accX": "acc_x",
            "accY": "acc_y",
            "accZ": "acc_z",
            "gyroX": "gyro_x",
            "gyroY": "gyro_y",
            "gyroZ": "gyro_z",
        }
    )

    validate_dataframe(
        df=df,
        file_path=file_path,
    )

    # 파일명으로 라벨 결정
    file_name = file_path.stem.strip().lower()

    if file_name.startswith("scratch"):
        file_label = "scratch"
    elif file_name.startswith("normal"):
        file_label = "normal"
    else:
        raise ValueError(
            f"파일명에서 라벨을 판단할 수 없습니다: "
            f"{file_path.name}"
        )

    file_features: list[
        dict[str, float | int | str]
    ] = []

    window_number = 0

    for start_index in range(
        0,
        len(df) - WINDOW_SIZE + 1,
        STEP_SIZE,
    ):
        end_index = start_index + WINDOW_SIZE

        window = df.iloc[start_index:end_index].copy()

        features = extract_window_features(
            window=window,
            source_file=file_path.name,
            window_number=window_number,
            file_label=file_label,
        )

        file_features.append(features)
        window_number += 1

    print(
        f"[처리 완료] {file_path.name}: "
        f"{len(file_features)}개 윈도우, "
        f"label={file_label}"
    )

    return file_features


def preprocess_all_files() -> pd.DataFrame:
    """raw 폴더의 모든 CSV를 전처리하여 하나로 합친다."""

    if not RAW_DIR.exists():
        raise FileNotFoundError(
            f"raw 데이터 폴더가 없습니다: {RAW_DIR}"
        )

    csv_files = sorted(RAW_DIR.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            f"{RAW_DIR}에 가상 CSV 파일이 없습니다. "
            f"먼저 make_dummy_data.py를 실행하세요."
        )

    all_features: list[
        dict[str, float | int | str]
    ] = []

    for file_path in csv_files:
        file_features = process_file(file_path)
        all_features.extend(file_features)

    features_df = pd.DataFrame(all_features)

    if features_df.empty:
        raise ValueError(
            "추출된 특징 데이터가 없습니다."
        )

    return features_df


def print_dataset_summary(
    features_df: pd.DataFrame,
) -> None:
    """생성된 특징 데이터셋의 기본 정보를 출력한다."""

    feature_columns = [
        column
        for column in features_df.columns
        if column not in {
            "source_file",
            "window_number",
            "window_start",
            "window_end",
            "label",
        }
    ]

    print("\n" + "=" * 55)
    print("전처리 완료")
    print(f"전체 학습 샘플: {len(features_df)}개")
    print(f"머신러닝 특징 수: {len(feature_columns)}개")

    print("\n라벨별 샘플 수")
    print(features_df["label"].value_counts())

    print("\n결측값 수")
    print(features_df.isnull().sum().sum())

    print(f"\n저장 위치: {OUTPUT_PATH}")
    print("=" * 55)


def main() -> None:
    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    features_df = preprocess_all_files()

    features_df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    print_dataset_summary(features_df)


if __name__ == "__main__":
    main()