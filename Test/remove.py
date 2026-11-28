import json
import os

import pandas as pd

TARGET_MODEL = "openai/gpt-6-luna"
FILES = [
    ("Data/JEE_benchmark_results.csv", "model_generations"),
    ("Data/JEE_eval_results.csv", "model_evaluations"),
]

for path, col in FILES:
    if not os.path.exists(path):
        continue
    df = pd.read_csv(path, dtype=str).fillna("")
    if col not in df.columns:
        continue

    removed = 0
    for idx, raw_val in df[col].items():
        if not raw_val.strip():
            continue
        data = json.loads(raw_val)
        if isinstance(data, dict) and TARGET_MODEL in data:
            del data[TARGET_MODEL]
            df.at[idx, col] = json.dumps(data, ensure_ascii=False)
            removed += 1

    tmp_path = f"{path}.tmp"
    df.to_csv(tmp_path, index=False, encoding="utf-8")
    os.replace(tmp_path, path)
    print(f"Removed '{TARGET_MODEL}' from {removed} row(s) in {path}")