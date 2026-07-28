from pathlib import Path
import json
import joblib
import numpy as np


SCALER_PATH = Path(
    "models/scratch_binary_scaler.pkl"
)

METADATA_PATH = Path(
    "models/scratch_binary_metadata.pkl"
)

OUTPUT_PATH = Path(
    "models/scratch_binary_config.json"
)


def convert_to_list(values):
    return np.asarray(
        values,
        dtype=float,
    ).tolist()


def main():
    if not SCALER_PATH.exists():
        raise FileNotFoundError(
            f"Scaler 파일이 없습니다: {SCALER_PATH}"
        )

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Metadata 파일이 없습니다: {METADATA_PATH}"
        )

    scaler = joblib.load(SCALER_PATH)
    metadata = joblib.load(METADATA_PATH)

    feature_columns = metadata["feature_columns"]

    if len(feature_columns) != len(scaler.mean_):
        raise ValueError(
            "feature_columns와 scaler 크기가 다릅니다."
        )

    config = {
        "feature_columns": feature_columns,
        "mean": convert_to_list(scaler.mean_),
        "scale": convert_to_list(scaler.scale_),
        "threshold": float(
            metadata.get("threshold", 0.5)
        ),
        "sample_rate": int(
            metadata.get("sample_rate", 50)
        ),
        "window_size": int(
            metadata.get("window_size", 100)
        ),
        "step_size": int(
            metadata.get("step_size", 50)
        ),
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            config,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(f"JSON 저장 완료: {OUTPUT_PATH}")
    print(f"특징 개수: {len(feature_columns)}")
    print(f"평균 개수: {len(config['mean'])}")
    print(f"표준편차 개수: {len(config['scale'])}")
    print(f"특징 순서: {feature_columns}")


if __name__ == "__main__":
    main()