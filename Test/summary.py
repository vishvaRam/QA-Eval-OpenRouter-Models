import json

import pandas as pd

INPUT_CSV = "Data/JEE_benchmark_results.csv"

df = pd.read_csv(INPUT_CSV, dtype=str).fillna("")

print("=" * 95)
print("1. DATASET OVERVIEW")
print("=" * 95)
print(f"Total Questions : {len(df)}")
print(f"Subjects        : {df['subject'].value_counts().to_dict()}")
print(f"Question Types  : {df['type'].value_counts().to_dict()}")
print(f"Has Image       : {df['has_image'].value_counts().to_dict()}")
if "difficulty" in df.columns and df["difficulty"].str.strip().any():
    print(f"Difficulty      : {df['difficulty'].value_counts().to_dict()}")

records: list[dict] = []
error_logs: list[dict] = []

for _, row in df.iterrows():
    qid = str(row["id"]).strip()
    raw_gen = row.get("model_generations", "").strip()
    gens = json.loads(raw_gen) if raw_gen else {}

    for model, entry in gens.items():
        if not isinstance(entry, dict):
            continue
        usage = entry.get("usage") or {}
        status = entry.get("status", "unknown")
        md_text = str(entry.get("explanation_markdown", "")).strip()
        final_ans = str(entry.get("final_answer", "")).strip()
        reasoning_text = str(entry.get("reasoning_text", "")).strip()

        if status != "success":
            error_logs.append(
                {
                    "model": model,
                    "id": qid,
                    "subject": row.get("subject", ""),
                    "type": row.get("type", ""),
                    "has_image": row.get("has_image", ""),
                    "error": str(entry.get("error", ""))[:140],
                }
            )

        records.append(
            {
                "id": qid,
                "model": model,
                "subject": row.get("subject", "Unknown"),
                "type": row.get("type", "Unknown"),
                "has_image": row.get("has_image", "False"),
                "status": status,
                "has_answer": bool(final_ans),
                "has_md": bool(md_text),
                "has_reasoning_text": bool(reasoning_text),
                "md_words": len(md_text.split()) if md_text else 0,
                "md_chars": len(md_text),
                "prompt_tokens": pd.to_numeric(
                    usage.get("prompt_tokens"), errors="coerce"
                ),
                "completion_tokens": pd.to_numeric(
                    usage.get("completion_tokens"), errors="coerce"
                ),
                "reasoning_tokens": pd.to_numeric(
                    usage.get("reasoning_tokens"), errors="coerce"
                ),
                "total_tokens": pd.to_numeric(
                    usage.get("total_tokens"), errors="coerce"
                ),
                "cost": pd.to_numeric(usage.get("cost"), errors="coerce"),
            }
        )

df_all = pd.DataFrame(records)

if df_all.empty:
    print("\nNo model generations found.")
    raise SystemExit(0)

print("\n" + "=" * 95)
print("2. GENERATION COMPLETION & COVERAGE BY MODEL")
print("=" * 95)
cov_summary = (
    df_all.groupby("model")
    .agg(
        total=("status", "count"),
        success=("status", lambda s: (s == "success").sum()),
        errors=("status", lambda s: (s != "success").sum()),
        success_rate_pct=("status", lambda s: round((s == "success").mean() * 100, 2)),
        with_final_ans=("has_answer", "sum"),
        with_reasoning_txt=("has_reasoning_text", "sum"),
    )
    .reset_index()
)
print(cov_summary.to_string(index=False))

print("\n" + "=" * 95)
print("3. TOKEN USAGE & COST BREAKDOWN BY MODEL")
print("=" * 95)
tok_summary = (
    df_all.groupby("model")
    .agg(
        avg_prompt=("prompt_tokens", lambda s: round(s.mean(), 1)),
        avg_comp=("completion_tokens", lambda s: round(s.mean(), 1)),
        avg_reason=("reasoning_tokens", lambda s: round(s.mean(), 1)),
        p50_total=("total_tokens", lambda s: round(s.median(), 1)),
        p95_total=("total_tokens", lambda s: round(s.quantile(0.95), 1)),
        max_total=(
            "total_tokens",
            lambda s: round(s.max(), 0) if pd.notna(s.max()) else 0,
        ),
        total_cost_usd=("cost", lambda s: round(s.sum(), 4)),
        avg_cost_per_q=("cost", lambda s: round(s.mean(), 6)),
        cost_per_1k_q=("cost", lambda s: round(s.mean() * 1000, 3)),
    )
    .reset_index()
)
print(tok_summary.to_string(index=False))

print("\n" + "=" * 95)
print("4. OUTPUT CARD VERBOSITY (explanation_markdown)")
print("=" * 95)
ok_only = df_all[df_all["status"] == "success"]
card_summary = (
    ok_only.groupby("model")
    .agg(
        avg_words=("md_words", lambda s: round(s.mean(), 1)),
        p50_words=("md_words", lambda s: round(s.median(), 1)),
        max_words=("md_words", "max"),
        avg_chars=("md_chars", lambda s: round(s.mean(), 1)),
    )
    .reset_index()
)
print(card_summary.to_string(index=False))

print("\n" + "=" * 95)
print("5. AVERAGE TOTAL TOKENS BY SUBJECT & IMAGE PRESENCE")
print("=" * 95)
by_subj = ok_only.pivot_table(
    index="model",
    columns="subject",
    values="total_tokens",
    aggfunc=lambda s: round(s.mean(), 1),
)
by_img = ok_only.pivot_table(
    index="model",
    columns="has_image",
    values="total_tokens",
    aggfunc=lambda s: round(s.mean(), 1),
).rename(columns={"False": "text_only_tok", "True": "with_image_tok"})
print(pd.concat([by_subj, by_img], axis=1).reset_index().to_string(index=False))

if error_logs:
    print("\n" + "=" * 95)
    print("6. FAILED GENERATION LOGS")
    print("=" * 95)
    print(pd.DataFrame(error_logs).to_string(index=False))


# ===============================================================================================
# 1. DATASET OVERVIEW
# ===============================================================================================
# Total Questions : 300
# Subjects        : {'physics': 100, 'chemistry': 100, 'mathematics': 100}
# Question Types  : {'mcq': 159, 'integer': 141}
# Has Image       : {'False': 195, 'True': 105}

# ===============================================================================================
# 2. GENERATION COMPLETION & COVERAGE BY MODEL
# ===============================================================================================
#                             model  total  success  errors  success_rate_pct  with_final_ans  with_reasoning_txt
#        anthropic/claude-haiku-5.5    300      300       0            100.00             300                   0
# deepseek/deepseek-v4.1-flash-1017    300      299       1             99.67             299                 296
#           google/gemini-3.7-flash    300      300       0            100.00             300                 298
#                 openai/gpt-6-luna    300      299       1             99.67             299                 189
#                z-ai/glm-5.3-flash    300      300       0            100.00             300                 246

# ===============================================================================================
# 3. TOKEN USAGE & COST BREAKDOWN BY MODEL
# ===============================================================================================
#                             model  avg_prompt  avg_comp  avg_reason  p50_total  p95_total  max_total  total_cost_usd  avg_cost_per_q  cost_per_1k_q
#        anthropic/claude-haiku-5.5      1567.0     599.6         0.0     2057.5     2773.4     9280.0          0.1369        0.000456          0.456
# deepseek/deepseek-v4.1-flash-1017       649.8    1483.6      1171.1     1376.0     5990.3    25066.0          0.2544        0.000851          0.851
#           google/gemini-3.7-flash       907.3    1397.5       998.2     1840.5     4050.7    25861.0          1.7763        0.005921          5.921
#                 openai/gpt-6-luna       723.1     548.3       275.1     1167.0     2233.9     4597.0          0.1039        0.000348          0.348
#                z-ai/glm-5.3-flash       623.4     548.4       173.2     1015.0     1938.0    17896.0          0.0587        0.000196          0.196

# ===============================================================================================
# 4. OUTPUT CARD VERBOSITY (explanation_markdown)
# ===============================================================================================
#                             model  avg_words  p50_words  max_words  avg_chars
#        anthropic/claude-haiku-5.5      124.8      115.0        298      914.6
# deepseek/deepseek-v4.1-flash-1017       86.1       82.0        152      701.9
#           google/gemini-3.7-flash      141.4      135.5        249      934.1
#                 openai/gpt-6-luna       75.3       73.0        291      600.5
#                z-ai/glm-5.3-flash       99.5       95.5        532      707.0

# ===============================================================================================
# 5. AVERAGE TOTAL TOKENS BY SUBJECT & IMAGE PRESENCE
# ===============================================================================================
#                             model  chemistry  mathematics  physics  text_only_tok  with_image_tok
#        anthropic/claude-haiku-5.5     2183.5       2175.4   2140.8         2076.0          2334.8
# deepseek/deepseek-v4.1-flash-1017     2568.9       2003.3   1832.5         1542.4          3241.6
#           google/gemini-3.7-flash     2597.8       2195.2   2121.4         1737.5          3358.4
#                 openai/gpt-6-luna     1321.3       1263.6   1228.9         1125.7          1540.6
#                z-ai/glm-5.3-flash     1051.2       1354.9   1109.3         1089.2          1325.3

# ===============================================================================================
# 6. FAILED GENERATION LOGS
# ===============================================================================================
#                             model             id   subject    type has_image                                                                                                                                             error
#                 openai/gpt-6-luna EdWjQl88zj1ryi   physics integer     False <failed_attempts>\n\n<generation number="1">\n<exception>\n    1 validation error for ModelSolutionOutput\n  Invalid JSON: EOF while parsing a st
# deepseek/deepseek-v4.1-flash-1017 0oD4tXwMDnmJ9d chemistry integer      True                                                                                        The output is incomplete due to a max_tokens length limit.
