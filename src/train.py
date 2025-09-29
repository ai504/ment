import argparse, os, sys, json
import pandas as pd
from pathlib import Path
from src.config import DEFAULT_COLUMNS, ARTIFACTS, MODEL_VERSION
from src.training_utils import train_and_save

def find_default_csv() -> str | None:
    default_paths = [
        "/mnt/data/synthetic_user_profiles_large (1).csv",
        "/mnt/data/synthetic_user_profiles_large.csv",
        "data/dataset.csv"
    ]
    for p in default_paths:
        if os.path.exists(p):
            return p
    return None

def load_or_dummy(csv_path: str | None) -> pd.DataFrame:
    if csv_path and os.path.exists(csv_path):
        print(f"[train] Loading CSV: {csv_path}")
        try:
            df = pd.read_csv(csv_path)
            return df
        except Exception as e:
            print(f"[train] Failed to read CSV ({e}). Falling back to dummy data.")
    print("[train] Using dummy dataset (10 rows).")
    data = [
        {"skills":"python,sql,pandas","interests":"data,ai","education_level":"bachelor","years_experience":1,"labels":"Data Analyst,Data Scientist"},
        {"skills":"javascript,react,css","interests":"web,ui","education_level":"bachelor","years_experience":0.5,"labels":"Frontend Developer"},
        {"skills":"java,spring,sql","interests":"backend,apis","education_level":"bachelor","years_experience":2,"labels":"Backend Developer,Software Engineer"},
        {"skills":"excel,sql,tableau","interests":"business,analytics","education_level":"bachelor","years_experience":1,"labels":"Business Analyst,Data Analyst"},
        {"skills":"pytorch,python,ml","interests":"ai,research","education_level":"master","years_experience":1.5,"labels":"ML Engineer,Data Scientist"},
        {"skills":"aws,linux,terraform","interests":"cloud,infra","education_level":"bachelor","years_experience":2,"labels":"DevOps Engineer,Cloud Engineer"},
        {"skills":"seo,copywriting,analytics","interests":"marketing,content","education_level":"diploma","years_experience":1,"labels":"Digital Marketer"},
        {"skills":"figma,ui,ux","interests":"design,product","education_level":"bachelor","years_experience":0.5,"labels":"UI/UX Designer"},
        {"skills":"sql,etl,airflow","interests":"pipelines,data","education_level":"bachelor","years_experience":2,"labels":"Data Engineer"},
        {"skills":"python,opencv","interests":"cv,ai","education_level":"master","years_experience":1,"labels":"Computer Vision Engineer"},
    ]
    return pd.DataFrame(data)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=None, help="Path to CSV")
    parser.add_argument("--columns", type=str, default=None, help="JSON mapping for column names")
    args = parser.parse_args()

    colmap = DEFAULT_COLUMNS.copy()
    if args.columns:
        try:
            colmap.update(json.loads(args.columns))
        except Exception as e:
            print(f"[train] Failed to parse --columns JSON: {e}")

    csv_path = args.data or find_default_csv()
    df = load_or_dummy(csv_path)

    missing = [colmap[k] for k in colmap if colmap[k] not in df.columns]
    if missing:
        print(f"[train] WARNING: Missing columns in CSV: {missing}. If using your dataset, pass --columns mapping.")

    meta = train_and_save(df, colmap)

    print(f"[train] Saved artifacts to: {ARTIFACTS['pipeline'].parent.resolve()}")
    print(f"[train] Training summary: {meta}")

if __name__ == "__main__":
    main()
