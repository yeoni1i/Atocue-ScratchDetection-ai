import os
from typing import Literal

import numpy as np
import pandas as pd

#가상 데이터 생성 코드 - 15초 동안 수집한 데이터 

RAW_DIR = "data/raw"

DURATION_SEC = 15
SAMPLE_RATE = 50
FILES_PER_MOTION = 3

MotionType = Literal["scratch", "walk", "head_touch"]

# 실행할 때마다 같은 데이터를 만들고 싶으면 숫자를 고정한다.
# 매번 다른 데이터를 만들고 싶다면 np.random.default_rng()로 변경한다.
rng = np.random.default_rng(seed=42)

os.makedirs(RAW_DIR, exist_ok=True)


def generate_sensor_data(
    duration_sec: int = DURATION_SEC,
    sample_rate: int = SAMPLE_RATE,
    motion_type: MotionType = "walk",
) -> pd.DataFrame:
    """
    지정한 행동 유형의 가상 가속도계·자이로스코프 데이터를 생성한다.

    Parameters
    ----------
    duration_sec:
        데이터 길이(초)
    sample_rate:
        초당 센서 측정 횟수. 50이면 50Hz
    motion_type:
        scratch, walk, head_touch 중 하나

    Returns
    -------
    pd.DataFrame
        timestamp, 가속도, 자이로스코프, label 컬럼을 포함한 데이터
    """

    if duration_sec <= 0:
        raise ValueError("duration_sec는 1 이상의 값이어야 합니다.")

    if sample_rate <= 0:
        raise ValueError("sample_rate는 1 이상의 값이어야 합니다.")

    valid_motion_types = {"scratch", "walk", "head_touch"}

    if motion_type not in valid_motion_types:
        raise ValueError(
            f"지원하지 않는 행동 유형입니다: {motion_type}. "
            f"가능한 값: {sorted(valid_motion_types)}"
        )

    num_samples = duration_sec * sample_rate

    # endpoint=False를 사용해야 50Hz 간격이 정확히 0.02초가 된다.
    timestamps = np.arange(num_samples) / sample_rate

    if motion_type == "scratch":
        # 긁기:
        # 짧고 반복적인 손목 왕복 움직임을 가정한다.
        # head_touch보다 주파수와 변화량이 크다.
        frequency = rng.uniform(1.5, 2.2)
        phase = rng.uniform(0, 2 * np.pi)
        amplitude = rng.uniform(1.2, 1.8)

        acc_x = (
            np.sin(2 * np.pi * frequency * timestamps + phase) * amplitude
            + rng.normal(0, 0.45, num_samples)
        )

        acc_y = (
            np.cos(2 * np.pi * frequency * timestamps + phase) * amplitude
            + rng.normal(0, 0.45, num_samples)
        )

        acc_z = (
            9.8
            + np.sin(2 * np.pi * frequency * 0.7 * timestamps) * 0.5
            + rng.normal(0, 0.65, num_samples)
        )

        gyro_x = (
            np.sin(2 * np.pi * frequency * 1.2 * timestamps + phase) * 1.8
            + rng.normal(0, 0.35, num_samples)
        )

        gyro_y = (
            np.cos(2 * np.pi * frequency * 1.2 * timestamps + phase) * 1.8
            + rng.normal(0, 0.35, num_samples)
        )

        gyro_z = (
            np.sin(2 * np.pi * frequency * 0.8 * timestamps) * 0.4
            + rng.normal(0, 0.25, num_samples)
        )

    elif motion_type == "head_touch":
        # 머리 만지기:
        # 손을 들어 머리에 접촉한 뒤 다시 내리는 동작을 가정한다.
        # 걷기보다는 변화가 크지만, 긁기처럼 빠르게 반복되지는 않는다.
        frequency = rng.uniform(0.35, 0.65)
        phase = rng.uniform(0, 2 * np.pi)
        amplitude = rng.uniform(0.65, 1.0)

        base_wave = np.sin(
            2 * np.pi * frequency * timestamps + phase
        )

        acc_x = (
            base_wave * amplitude
            + rng.normal(0, 0.22, num_samples)
        )

        acc_y = (
            np.cos(
                2 * np.pi * frequency * timestamps + phase
            ) * amplitude
            + rng.normal(0, 0.22, num_samples)
        )

        acc_z = (
            9.8
            + np.sin(
                2 * np.pi * frequency * 0.5 * timestamps
            ) * 0.35
            + rng.normal(0, 0.35, num_samples)
        )

        gyro_x = (
            np.sin(
                2 * np.pi * frequency * timestamps + phase
            ) * 0.85
            + rng.normal(0, 0.18, num_samples)
        )

        gyro_y = (
            np.cos(
                2 * np.pi * frequency * timestamps + phase
            ) * 0.85
            + rng.normal(0, 0.18, num_samples)
        )

        gyro_z = (
            np.sin(
                2 * np.pi * frequency * 0.7 * timestamps
            ) * 0.3
            + rng.normal(0, 0.15, num_samples)
        )

    else:
        # 걷기:
        # 비교적 규칙적이고 완만한 움직임을 가정한다.
        frequency = rng.uniform(0.8, 1.2)
        phase = rng.uniform(0, 2 * np.pi)
        amplitude = rng.uniform(0.2, 0.4)

        acc_x = (
            np.sin(
                2 * np.pi * frequency * timestamps + phase
            ) * amplitude
            + rng.normal(0, 0.12, num_samples)
        )

        acc_y = (
            np.cos(
                2 * np.pi * frequency * timestamps + phase
            ) * amplitude
            + rng.normal(0, 0.12, num_samples)
        )

        acc_z = (
            9.8
            + np.sin(
                2 * np.pi * frequency * 2 * timestamps
            ) * 0.25
            + rng.normal(0, 0.18, num_samples)
        )

        gyro_x = (
            np.sin(
                2 * np.pi * frequency * timestamps
            ) * 0.15
            + rng.normal(0, 0.08, num_samples)
        )

        gyro_y = (
            np.cos(
                2 * np.pi * frequency * timestamps
            ) * 0.15
            + rng.normal(0, 0.08, num_samples)
        )

        gyro_z = rng.normal(0, 0.08, num_samples)

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "acc_x": acc_x,
            "acc_y": acc_y,
            "acc_z": acc_z,
            "gyro_x": gyro_x,
            "gyro_y": gyro_y,
            "gyro_z": gyro_z,
            "label": motion_type,
        }
    )


def remove_old_dummy_files() -> None:
    """
    이전 실행에서 생성된 dummy CSV를 제거한다.

    같은 이름의 파일은 어차피 덮어쓰지만, 과거에 생성한 불필요한
    dummy 파일이 남는 것을 방지하기 위해 실행한다.
    """

    if not os.path.exists(RAW_DIR):
        return

    for filename in os.listdir(RAW_DIR):
        if "_dummy_" in filename and filename.endswith(".csv"):
            file_path = os.path.join(RAW_DIR, filename)
            os.remove(file_path)


def save_dummy_data() -> None:
    """세 행동 데이터를 각각 3개씩 생성하여 CSV로 저장한다."""

    motion_types: list[MotionType] = [
        "scratch",
        "walk",
        "head_touch",
    ]

    remove_old_dummy_files()

    generated_files: list[str] = []

    for motion_type in motion_types:
        for file_number in range(1, FILES_PER_MOTION + 1):
            sensor_df = generate_sensor_data(
                duration_sec=DURATION_SEC,
                sample_rate=SAMPLE_RATE,
                motion_type=motion_type,
            )

            filename = (
                f"{motion_type}_dummy_{file_number:02d}.csv"
            )

            file_path = os.path.join(RAW_DIR, filename)

            sensor_df.to_csv(
                file_path,
                index=False,
                encoding="utf-8-sig",
            )

            generated_files.append(file_path)

    print("=" * 50)
    print("가상 센서 데이터 생성 완료")
    print(f"저장 위치: {RAW_DIR}")
    print(f"행동 종류: {len(motion_types)}개")
    print(f"행동별 파일: {FILES_PER_MOTION}개")
    print(f"전체 파일: {len(generated_files)}개")
    print(
        f"파일당 데이터: "
        f"{DURATION_SEC * SAMPLE_RATE}행"
    )
    print("=" * 50)

    for file_path in generated_files:
        print(f"- {file_path}")

TEST_DIR = "data/test"


if __name__ == "__main__":
    save_dummy_data()
