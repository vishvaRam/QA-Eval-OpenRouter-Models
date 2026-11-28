import json
import os

import pandas as pd

INPUT_CSV = "Data/JEE_explanations.csv"
OUTPUT_CSV = "Data/JEE_sampled_english_100_per_subject.csv"
SAMPLES_PER_SUBJECT = 100
RANDOM_SEED = 42


def get_english_question(row: pd.Series) -> str:
    """Extracts English question text from 'english' column or JSON 'question' column."""
    eng = str(row.get("english", "")).strip()
    if eng and eng.lower() != "nan":
        return eng

    q_raw = str(row.get("question", "")).strip()
    if q_raw and q_raw.lower() != "nan":
        try:
            q_dict = json.loads(q_raw)
            return str(q_dict.get("english", "")).strip()
        except json.JSONDecodeError:
            pass
    return ""


def get_english_field(raw_val: str) -> str:
    """Extracts only the 'english' key from JSON fields like options, answer, or explanation."""
    val = str(raw_val).strip()
    if not val or val.lower() == "nan":
        return ""
    try:
        parsed = json.loads(val)
        if isinstance(parsed, dict) and "english" in parsed:
            eng_part = parsed["english"]
            return (
                json.dumps(eng_part, ensure_ascii=False)
                if isinstance(eng_part, (list, dict))
                else str(eng_part)
            )
    except json.JSONDecodeError:
        pass
    return val


def print_sample_summary(df: pd.DataFrame) -> None:
    """Prints detailed breakdowns of the sampled dataset."""
    print("=" * 55)
    print(f"SAMPLE SUMMARY (Total Questions: {len(df)})")
    print("=" * 55)

    print("\n1. Image vs. Text-Only Count per Subject:")
    img_ct = pd.crosstab(
        df["subject"], df["has_image"], margins=True, margins_name="Total"
    )
    img_ct.columns = [
        "Text Only (False)" if c is False else "With Image (True)" if c is True else c
        for c in img_ct.columns
    ]
    print(img_ct)

    print("\n2. Question Type (MCQ vs. Integer) per Subject:")
    type_ct = pd.crosstab(df["subject"], df["type"], margins=True, margins_name="Total")
    print(type_ct)

    print("\n3. Full Breakdown (Subject × Has Image × Type):")
    full_ct = pd.crosstab(
        [df["subject"], df["has_image"]],
        df["type"],
        margins=True,
        margins_name="Total",
    )
    print(full_ct)

    if "explanation_markdown" in df.columns:
        valid_exp = df["explanation_markdown"].notna() & (
            df["explanation_markdown"].astype(str).str.strip() != ""
        )
        print(
            f"\n4. Questions with valid 'explanation_markdown': {valid_exp.sum()} / {len(df)}"
        )
    print("=" * 55)


def create_english_sample():
    df = pd.read_csv(INPUT_CSV)

    # 1. Normalize columns and filter valid types (mcq & integer) and subjects
    df["subject_clean"] = df["subject"].astype(str).str.strip().str.lower()
    df["type_clean"] = df["type"].astype(str).str.strip().str.lower()
    df["has_image_bool"] = df["has_image"].astype(str).str.strip().str.lower() == "true"

    df = df[
        df["subject_clean"].isin(["physics", "chemistry", "mathematics"])
        & df["type_clean"].isin(["mcq", "integer"])
    ].copy()

    # 2. Extract English-only content and drop rows without English question text
    df["english_question"] = df.apply(get_english_question, axis=1)
    df = df[df["english_question"] != ""].copy()

    # Strip Hindi from JSON columns so only English remains
    for col in ["options", "answer", "explanation"]:
        if col in df.columns:
            df[f"{col}_english"] = df[col].apply(get_english_field)

    # 3. Sample 100 questions per subject, balanced across (has_image, type) buckets
    sampled_dfs = []
    buckets = [(False, "mcq"), (False, "integer"), (True, "mcq"), (True, "integer")]
    target_per_bucket = SAMPLES_PER_SUBJECT // len(buckets)  # 25 per combination

    for subj in ["physics", "chemistry", "mathematics"]:
        subj_df = df[df["subject_clean"] == subj]
        subj_parts = []
        selected_ids = set()

        # First pass: take up to 25 from each of the 4 (has_image, type) buckets
        for has_img, q_type in buckets:
            bucket_df = subj_df[
                (subj_df["has_image_bool"] == has_img)
                & (subj_df["type_clean"] == q_type)
            ]
            take = min(len(bucket_df), target_per_bucket)
            if take > 0:
                part = bucket_df.sample(n=take, random_state=RANDOM_SEED)
                subj_parts.append(part)
                selected_ids.update(part["id"])

        # Second pass: backfill any shortfall from remaining questions in the same subject
        current_count = sum(len(p) for p in subj_parts)
        shortfall = SAMPLES_PER_SUBJECT - current_count
        if shortfall > 0:
            remaining_df = subj_df[~subj_df["id"].isin(selected_ids)]
            backfill = remaining_df.sample(
                n=min(len(remaining_df), shortfall), random_state=RANDOM_SEED
            )
            subj_parts.append(backfill)

        sampled_dfs.append(pd.concat(subj_parts, ignore_index=True))

    final_df = pd.concat(sampled_dfs, ignore_index=True)

    # 4. Keep relevant English-only columns
    keep_columns = [
        "id",
        "source_question_id",
        "exam_group",
        "goal",
        "subject",
        "chapter",
        "topic",
        "year",
        "paper_title",
        "difficulty",
        "has_image",
        "type",
        "english_question",
        "options_english",
        "correct_options",
        "answer_english",
        "correct_display_id",
        "correct_answer",
        "explanation_markdown",
    ]
    keep_columns = [c for c in keep_columns if c in final_df.columns]
    final_df = final_df[keep_columns]

    os.makedirs(os.path.dirname(OUTPUT_CSV) or ".", exist_ok=True)
    final_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")

    print(f"Saved sampled CSV to: {OUTPUT_CSV}\n")
    print_sample_summary(final_df)


if __name__ == "__main__":
    create_english_sample()

# =======================================================
# SAMPLE SUMMARY (Total Questions: 300)
# =======================================================

# 1. Image vs. Text-Only Count per Subject:
#              Text Only (False)  With Image (True)  Total
# subject
# chemistry                   53                 47    100
# mathematics                 92                  8    100
# physics                     50                 50    100
# Total                      195                105    300

# 2. Question Type (MCQ vs. Integer) per Subject:
# type         integer  mcq  Total
# subject
# chemistry         49   51    100
# mathematics       42   58    100
# physics           50   50    100
# Total            141  159    300

# 3. Full Breakdown (Subject × Has Image × Type):
# type                   integer  mcq  Total
# subject     has_image
# chemistry   False           27   26     53
#             True            22   25     47
# mathematics False           39   53     92
#             True             3    5      8
# physics     False           25   25     50
#             True            25   25     50
# Total                      141  159    300

# 4. Questions with valid 'explanation_markdown': 300 / 300
