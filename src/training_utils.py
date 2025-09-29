from typing import Dict, Tuple, List
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MultiLabelBinarizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score
from .features import ListJoiner
from .config import ARTIFACTS

def prepare_dataframe(df: pd.DataFrame, columns: Dict[str,str]) -> Tuple[pd.DataFrame, List[List[str]]]:
    label_col = columns["labels"]
    labels = []
    for v in df[label_col].fillna(""):
        if isinstance(v, list):
            labels.append([str(x).strip() for x in v if str(x).strip()])
        else:
            labels.append([p.strip() for p in str(v).split(",") if p.strip()])
    df = df.copy()
    df["__labels_list__"] = labels
    return df, labels

def build_pipeline() -> ColumnTransformer:
    text_union = Pipeline(steps=[
        ("joiner", ListJoiner(sep=" ")),
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1,2)))
    ])

    pre = ColumnTransformer(
        transformers=[
            ("text_skills", text_union, ["skills"]),
            ("text_interests", text_union, ["interests"]),
            ("edu_onehot", OneHotEncoder(handle_unknown="ignore"), ["education_level"]),
            ("years_scale", StandardScaler(with_mean=False), ["years_experience"]),
        ],
        remainder="drop",
        sparse_threshold=0.3
    )
    clf = OneVsRestClassifier(LogisticRegression(max_iter=200))
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    return pipe

def train_and_save(df: pd.DataFrame, columns: Dict[str,str]) -> Dict:
    df = df.rename(columns={
        columns["skills"]:"skills",
        columns["interests"]:"interests",
        columns["education_level"]:"education_level",
        columns["years_experience"]:"years_experience",
        columns["labels"]:"labels",
    })

    df, labels_list = prepare_dataframe(df, {"labels":"labels"})

    mlb = MultiLabelBinarizer()
    Y = mlb.fit_transform(labels_list)

    X = df[["skills","interests","education_level","years_experience"]].copy()
    pipe = build_pipeline()

    X_train, X_val, Y_train, Y_val = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )
    pipe.fit(X_train, Y_train)
    try:
        Y_prob = pipe.predict_proba(X_val)
        lrap = average_precision_score(Y_val, Y_prob, average="samples")
    except Exception:
        lrap = float("nan")

    joblib.dump(pipe, ARTIFACTS["pipeline"])
    joblib.dump(mlb, ARTIFACTS["label_binarizer"])
    with open(ARTIFACTS["labels_json"], "w", encoding="utf-8") as f:
        json.dump({"classes": mlb.classes_.tolist()}, f, indent=2)
    meta = {
        "lrap": float(lrap),
        "n_classes": int(Y.shape[1]) if Y.size else 0,
        "n_samples": int(X.shape[0]),
    }
    with open(ARTIFACTS["metadata_json"], "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta
