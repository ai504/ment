from pathlib import Path

MODEL_DIR = Path("models") / "v1"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

ARTIFACTS = {
    "pipeline": MODEL_DIR / "pipeline.joblib",
    "label_binarizer": MODEL_DIR / "label_binarizer.joblib",
    "labels_json": MODEL_DIR / "labels.json",
    "metadata_json": MODEL_DIR / "metadata.json",
}

DEFAULT_COLUMNS = {
    "skills": "skills",
    "interests": "interests",
    "education_level": "education_level",
    "years_experience": "years_experience",
    "labels": "labels",
}

MODEL_VERSION = "v1"
