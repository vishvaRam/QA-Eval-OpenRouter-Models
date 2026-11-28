import json
import os

import pandas as pd

EVAL_CSV = "Data/JEE_eval_results.csv"
BENCH_CSV = "Data/JEE_benchmark_results.csv"

eval_df = pd.read_csv(EVAL_CSV, dtype=str).fillna("")
bench_map: dict[str, dict] = {}
if os.path.exists(BENCH_CSV):
    bench_df = pd.read_csv(BENCH_CSV, dtype=str).fillna("")
    for _, r in bench_df.iterrows():
        raw_g = r.get("model_generations", "").strip()
        bench_map[str(r["id"]).strip()] = json.loads(raw_g) if raw_g else {}

records: list[dict] = []
for _, row in eval_df.iterrows():
    qid = str(row["id"]).strip()
    raw_eval = row.get("model_evaluations", "").strip()
    evals = json.loads(raw_eval) if raw_eval else {}

    # Prefer latest generations from BENCH_CSV if available, fallback to EVAL_CSV
    raw_gen = row.get("model_generations", "").strip()
    eval_gens = json.loads(raw_gen) if raw_gen else {}
    bench_gens = bench_map.get(qid, {})
    merged_gens = {**eval_gens, **bench_gens}

    for model, ev in evals.items():
        if not isinstance(ev, dict) or ev.get("status") == "error":
            continue
        gen = merged_gens.get(model) if isinstance(merged_gens.get(model), dict) else {}
        usage = gen.get("usage") or {}
        eval_usage = (ev.get("raw_decision") or {}).get("usage") or {}

        records.append(
            {
                "id": qid,
                "model": model,
                "subject": row.get("subject", "Unknown"),
                "type": row.get("type", "Unknown"),
                "has_image": row.get("has_image", "False"),
                "year": row.get("year", "Unknown"),
                "is_correct": bool(ev.get("is_correct", False)),
                "noul_score": pd.to_numeric(ev.get("is_correct_score"), errors="coerce"),
                "error_type": ev.get("error_type", "unknown"),
                "error_conf": pd.to_numeric(ev.get("error_type_confidence"), errors="coerce"),
                "prompt_tokens": pd.to_numeric(usage.get("prompt_tokens"), errors="coerce"),
                "completion_tokens": pd.to_numeric(usage.get("completion_tokens"), errors="coerce"),
                "reasoning_tokens": pd.to_numeric(usage.get("reasoning_tokens"), errors="coerce"),
                "total_tokens": pd.to_numeric(usage.get("total_tokens"), errors="coerce"),
                "cost": pd.to_numeric(usage.get("cost"), errors="coerce"),
                "eval_cost": pd.to_numeric(eval_usage.get("cost"), errors="coerce"),
            }
        )

df = pd.DataFrame(records)

print("=" * 105)
print("1. OVERALL LEADERBOARD, TOKEN COUNTS & COST-EFFICIENCY")
print("=" * 105)
overall = (
    df.groupby("model")
    .agg(
        evals=("is_correct", "count"),
        correct=("is_correct", "sum"),
        accuracy=("is_correct", lambda s: round(s.mean() * 100, 2)),
        mean_prob=("noul_score", lambda s: round(s.mean(), 4)),
        total_toks=("total_tokens", lambda s: int(s.sum())),
        avg_toks=("total_tokens", lambda s: round(s.mean(), 1)),
        total_reason_toks=("reasoning_tokens", lambda s: int(s.sum())),
        avg_reason_toks=("reasoning_tokens", lambda s: round(s.mean(), 1)),
        reason_share_pct=(
            "reasoning_tokens",
            lambda s: round(
                (s.sum() / max(df.loc[s.index, "completion_tokens"].sum(), 1)) * 100, 1
            ),
        ),
        gen_cost_usd=("cost", lambda s: round(s.sum(), 4)),
        cost_per_correct_usd=(
            "cost",
            lambda s: round(s.sum() / max(df.loc[s.index, "is_correct"].sum(), 1), 6),
        ),
    )
    .sort_values("accuracy", ascending=False)
    .reset_index()
)
print(overall.to_string(index=False))

print("\n" + "=" * 105)
print("2. DETAILED TOKEN BREAKDOWN (PROMPT vs COMPLETION vs REASONING)")
print("=" * 105)
tok_detail = (
    df.groupby("model")
    .agg(
        sum_prompt=("prompt_tokens", lambda s: int(s.sum())),
        avg_prompt=("prompt_tokens", lambda s: round(s.mean(), 1)),
        sum_completion=("completion_tokens", lambda s: int(s.sum())),
        avg_completion=("completion_tokens", lambda s: round(s.mean(), 1)),
        sum_reasoning=("reasoning_tokens", lambda s: int(s.sum())),
        avg_reasoning=("reasoning_tokens", lambda s: round(s.mean(), 1)),
        p50_total=("total_tokens", lambda s: round(s.median(), 1)),
        p95_total=("total_tokens", lambda s: round(s.quantile(0.95), 1)),
        max_total=("total_tokens", lambda s: int(s.max()) if pd.notna(s.max()) else 0),
    )
    .reset_index()
)
print(tok_detail.to_string(index=False))

print("\n" + "=" * 105)
print("3. ACCURACY BY SUBJECT (%)")
print("=" * 105)
by_subj = (
    df.pivot_table(
        index="model",
        columns="subject",
        values="is_correct",
        aggfunc=lambda s: round(s.mean() * 100, 2),
    )
    .reset_index()
)
print(by_subj.to_string(index=False))

print("\n" + "=" * 105)
print("4. AVERAGE REASONING TOKENS & COST BY SUBJECT")
print("=" * 105)
reason_subj = df.pivot_table(
    index="model",
    columns="subject",
    values="reasoning_tokens",
    aggfunc=lambda s: round(s.mean(), 1),
).add_prefix("reason_tok_")
cost_subj = df.pivot_table(
    index="model",
    columns="subject",
    values="cost",
    aggfunc=lambda s: round(s.sum(), 4),
).add_prefix("cost_")
print(pd.concat([reason_subj, cost_subj], axis=1).reset_index().to_string(index=False))

print("\n" + "=" * 105)
print("5. CORRECT vs INCORRECT TOKEN & REASONING EFFORT COMPARISON")
print("=" * 105)
corr_vs_incorr = (
    df.pivot_table(
        index="model",
        columns="is_correct",
        values=["total_tokens", "reasoning_tokens", "cost"],
        aggfunc=lambda s: round(s.mean(), 2),
    )
    .rename(columns={False: "wrong", True: "correct"})
)
corr_vs_incorr.columns = [f"{metric}_{outcome}" for metric, outcome in corr_vs_incorr.columns]
print(corr_vs_incorr.reset_index().to_string(index=False))

print("\n" + "=" * 105)
print("6. ACCURACY BY QUESTION FORMAT (MCQ vs INTEGER) & IMAGE MODALITY (%)")
print("=" * 105)
by_type = df.pivot_table(
    index="model",
    columns="type",
    values="is_correct",
    aggfunc=lambda s: round(s.mean() * 100, 2),
)
by_img = df.pivot_table(
    index="model",
    columns="has_image",
    values="is_correct",
    aggfunc=lambda s: round(s.mean() * 100, 2),
).rename(columns={"False": "text_only_pct", "True": "with_image_pct"})
slice_df = pd.concat([by_type, by_img], axis=1)
slice_df["image_drop_pct"] = (slice_df["with_image_pct"] - slice_df["text_only_pct"]).round(2)
print(slice_df.reset_index().to_string(index=False))

print("\n" + "=" * 105)
print("7. ERROR TAXONOMY BREAKDOWN")
print("=" * 105)
err_df = (
    df.pivot_table(
        index="model",
        columns="error_type",
        values="is_correct",
        aggfunc="count",
        fill_value=0,
    )
    .reset_index()
)
print(err_df.to_string(index=False))

print("\n" + "=" * 105)
print("8. QUESTION CONSENSUS DISTRIBUTION (SOLVED BY K MODELS)")
print("=" * 105)
piv = df.pivot(index="id", columns="model", values="is_correct")
consensus = piv.sum(axis=1).value_counts().sort_index()
for k, cnt in consensus.items():
    print(f"Solved by {int(k)}/{piv.shape[1]} models : {cnt:3d} questions ({cnt / len(piv) * 100:5.1f}%)")

print("\n" + "=" * 105)
print("9. HEAD-TO-HEAD WIN MATRIX (ROW SOLVED, COLUMN MISSED)")
print("=" * 105)
models = list(overall["model"])
win_rows = []
for m1 in models:
    row_dict = {"model": m1}
    for m2 in models:
        row_dict[m2.split("/")[-1]] = int(((piv[m1] == True) & (piv[m2] == False)).sum())
    win_rows.append(row_dict)
print(pd.DataFrame(win_rows).to_string(index=False))

total_eval_cost = df["eval_cost"].sum()
total_gen_cost = df["cost"].sum()
print("\n" + "=" * 105)
print(f"TOTAL GENERATION SPEND : ${total_gen_cost:.4f} | TOTAL EVALUATOR SPEND (liquid/d1.2-ultra): ${total_eval_cost:.4f}")
print("=" * 105)

# =========================================================================================================
# 1. OVERALL LEADERBOARD, TOKEN COUNTS & COST-EFFICIENCY
# =========================================================================================================
#                             model  evals  correct  accuracy  mean_prob  total_toks  avg_toks  total_reason_toks  avg_reason_toks  reason_share_pct  gen_cost_usd  cost_per_correct_usd
#           google/gemini-3.7-flash    300      264    88.00     0.8785      691440    2304.8             299465            998.2              71.4        1.7763              0.006728
# deepseek/deepseek-v4.1-flash-1017    300      262    87.33     0.8669      637893    2133.4             350151           1171.1              78.9        0.2544              0.000971
#                 openai/gpt-6-luna    300      250    83.33     0.8223      380151    1271.4              82260            275.1              50.2        0.1039              0.000416
#                z-ai/glm-5.3-flash    300      217    72.33     0.7210      351540    1171.8              51949            173.2              31.6        0.0587              0.000270
#        anthropic/claude-haiku-5.5    300      215    71.67     0.7157      649978    2166.6                  0              0.0               0.0        0.1369              0.000637

# =========================================================================================================
# 2. DETAILED TOKEN BREAKDOWN (PROMPT vs COMPLETION vs REASONING)
# =========================================================================================================
#                             model  sum_prompt  avg_prompt  sum_completion  avg_completion  sum_reasoning  avg_reasoning  p50_total  p95_total  max_total
#        anthropic/claude-haiku-5.5      470104      1567.0          179874           599.6              0            0.0     2057.5     2773.4       9280
# deepseek/deepseek-v4.1-flash-1017      194288       649.8          443605          1483.6         350151         1171.1     1376.0     5990.3      25066
#           google/gemini-3.7-flash      272197       907.3          419243          1397.5         299465          998.2     1840.5     4050.7      25861
#                 openai/gpt-6-luna      216221       723.1          163930           548.3          82260          275.1     1167.0     2233.9       4597
#                z-ai/glm-5.3-flash      187007       623.4          164533           548.4          51949          173.2     1015.0     1938.0      17896

# =========================================================================================================
# 3. ACCURACY BY SUBJECT (%)
# =========================================================================================================
#                             model  chemistry  mathematics  physics
#        anthropic/claude-haiku-5.5       68.0         68.0     79.0
# deepseek/deepseek-v4.1-flash-1017       76.0         93.0     93.0
#           google/gemini-3.7-flash       73.0         94.0     97.0
#                 openai/gpt-6-luna       75.0         85.0     90.0
#                z-ai/glm-5.3-flash       70.0         66.0     81.0

# =========================================================================================================
# 4. AVERAGE REASONING TOKENS & COST BY SUBJECT
# =========================================================================================================
#                             model  reason_tok_chemistry  reason_tok_mathematics  reason_tok_physics  cost_chemistry  cost_mathematics  cost_physics
#        anthropic/claude-haiku-5.5                   0.0                     0.0                 0.0          0.0438            0.0503        0.0428
# deepseek/deepseek-v4.1-flash-1017                1594.0                  1069.0               854.5          0.1085            0.0771        0.0688
#           google/gemini-3.7-flash                1198.1                  1131.0               665.6          0.6680            0.6426        0.4657
#                 openai/gpt-6-luna                 315.8                   337.3               171.2          0.0362            0.0379        0.0299
#                z-ai/glm-5.3-flash                  96.5                   289.8               133.2          0.0180            0.0219        0.0189

# =========================================================================================================
# 5. CORRECT vs INCORRECT TOKEN & REASONING EFFORT COMPARISON
# =========================================================================================================
#                             model  cost_wrong  cost_correct  reasoning_tokens_wrong  reasoning_tokens_correct  total_tokens_wrong  total_tokens_correct
#        anthropic/claude-haiku-5.5        0.00          0.00                    0.00                      0.00             2229.85               2141.59
# deepseek/deepseek-v4.1-flash-1017        0.00          0.00                 2820.00                    938.21             3832.81               1893.43
#           google/gemini-3.7-flash        0.01          0.01                 2295.61                    821.30             3548.97               2135.14
#                 openai/gpt-6-luna        0.00          0.00                  416.16                    247.47             1341.29               1257.71
#                z-ai/glm-5.3-flash        0.00          0.00                  251.95                    143.03             1208.17               1157.89

# =========================================================================================================
# 6. ACCURACY BY QUESTION FORMAT (MCQ vs INTEGER) & IMAGE MODALITY (%)
# =========================================================================================================
#                             model  integer   mcq  text_only_pct  with_image_pct  image_drop_pct
#        anthropic/claude-haiku-5.5    76.60 67.30          76.41           62.86          -13.55
# deepseek/deepseek-v4.1-flash-1017    95.04 80.50          91.79           79.05          -12.74
#           google/gemini-3.7-flash    95.74 81.13          91.79           80.95          -10.84
#                 openai/gpt-6-luna    89.36 77.99          84.62           80.95           -3.67
#                z-ai/glm-5.3-flash    76.60 68.55          75.38           66.67           -8.71

# =========================================================================================================
# 7. ERROR TAXONOMY BREAKDOWN
# =========================================================================================================
#                             model  exact_or_equivalent  missing_or_unparseable  unit_or_rounding_mismatch  wrong_value
#        anthropic/claude-haiku-5.5                  219                       5                          6           70
# deepseek/deepseek-v4.1-flash-1017                  266                       3                          5           26
#           google/gemini-3.7-flash                  266                       0                          3           31
#                 openai/gpt-6-luna                  253                      15                          6           26
#                z-ai/glm-5.3-flash                  220                       2                          8           70

# =========================================================================================================
# 8. QUESTION CONSENSUS DISTRIBUTION (SOLVED BY K MODELS)
# =========================================================================================================
# Solved by 0/5 models :  20 questions (  6.7%)
# Solved by 1/5 models :  10 questions (  3.3%)
# Solved by 2/5 models :   9 questions (  3.0%)
# Solved by 3/5 models :  30 questions ( 10.0%)
# Solved by 4/5 models :  65 questions ( 21.7%)
# Solved by 5/5 models : 166 questions ( 55.3%)

# =========================================================================================================
# 9. HEAD-TO-HEAD WIN MATRIX (ROW SOLVED, COLUMN MISSED)
# =========================================================================================================
#                             model  gemini-3.7-flash  deepseek-v4.1-flash-1017  gpt-6-luna  glm-5.3-flash  claude-haiku-5.5
#           google/gemini-3.7-flash                 0                         9          21             55                57
# deepseek/deepseek-v4.1-flash-1017                 7                         0          19             55                53
#                 openai/gpt-6-luna                 7                         7           0             52                50
#                z-ai/glm-5.3-flash                 8                        10          19              0                39
#        anthropic/claude-haiku-5.5                 8                         6          15             37                 0

# =========================================================================================================
# TOTAL GENERATION SPEND : $2.3303 | TOTAL EVALUATOR SPEND (liquid/d1.2-ultra): $0.0322
# =========================================================================================================