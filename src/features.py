from typing import List
import numpy as np

class ListJoiner:
    def __init__(self, sep: str = " "):
        self.sep = sep
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        def norm(v):
            if isinstance(v, list):
                return self.sep.join(map(str, v))
            if isinstance(v, str):
                parts = [p.strip() for p in v.split(",") if p.strip()]
                return self.sep.join(parts)
            return ""
        return np.array([norm(v) for v in X])

def ensure_lists(row, columns: List[str]):
    for c in columns:
        v = row.get(c, [])
        if isinstance(v, str):
            row[c] = [p.strip() for p in v.split(",") if p.strip()]
        elif not isinstance(v, list):
            row[c] = []
    return row
