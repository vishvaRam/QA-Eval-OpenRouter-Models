import asyncio
import base64
import io
import json
import mimetypes
import os
import re
from datetime import UTC, datetime
from typing import Any

import httpx
import pandas as pd
from dotenv import load_dotenv
from PIL import Image
from tqdm.asyncio import tqdm

load_dotenv()

# ==============================================================================
# CONFIGURATION
# ==============================================================================
INPUT_CSV = "Data/JEE_benchmark_results.csv"
OUTPUT_CSV = "Data/JEE_eval_results.csv"
GENERATIONS_COLUMN = "model_generations"
EVALUATIONS_COLUMN = "model_evaluations"

DECISIONS_ENDPOINT = "https://openrouter.ai/api/alpha/decisions"
EVAL_MODEL_NAME = "liquid/d1.3-ultra"
NOUL_THRESHOLD = 0.5  # Probability threshold for type="noul" decisions

# Liquid d1.2-ultra enforces max 8 images and <= 4.5 MB total request body
MAX_IMAGES_PER_REQUEST = 8
MAX_SINGLE_IMAGE_BYTES = 1_500_000  # ~1.5 MB raw image cap so base64 stays well under 4.5 MB

# Optionally restrict evaluation to specific model keys (set to None to evaluate all models found)
TARGET_MODELS: list[str] | None = None

MAX_CONCURRENCY = 50
REQUEST_TIMEOUT = 90.0
MAX_RETRIES = 4
LIMIT = None  # Set to an integer (e.g., 10) for quick testing, or None for all rows

# Regex to extract image URLs (excluding .svg)
IMAGE_URL_REGEX = re.compile(
    r"!\[.*?\]\((https?://[^\s\)]+?\.(?:png|jpg|jpeg|webp))\)|(https?://[^\s\)]+\.(?:png|jpg|jpeg|webp))",
    re.IGNORECASE,
)

# In-memory cache so identical question images are downloaded/encoded once across all models
IMAGE_DATA_URL_CACHE: dict[str, str] = {}
IMAGE_FETCH_LOCKS: dict[str, asyncio.Lock] = {}


def parse_json_dict(raw_val: str) -> dict[str, Any]:
    """Safely parses a JSON cell into a Python dict."""
    if not raw_val or not str(raw_val).strip():
        return {}
    try:
        parsed = json.loads(str(raw_val))
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def extract_image_urls(text: str) -> list[str]:
    """Extracts non-SVG image URLs from markdown or plain text."""
    if not text:
        return []
    matches = IMAGE_URL_REGEX.findall(text)
    urls = []
    for m in matches:
        url = m[0] or m[1]
        if url and not url.lower().endswith(".svg") and url not in urls:
            urls.append(url)
    return urls


def compress_image_bytes(raw_bytes: bytes, mime_type: str) -> tuple[bytes, str]:
    """Ensures image is PNG/JPEG/WEBP and downscales/compresses if above MAX_SINGLE_IMAGE_BYTES."""
    if len(raw_bytes) <= MAX_SINGLE_IMAGE_BYTES and mime_type in (
        "image/png",
        "image/jpeg",
        "image/webp",
    ):
        return raw_bytes, mime_type

    img = Image.open(io.BytesIO(raw_bytes))
    if img.mode in ("RGBA", "P", "LA"):
        background = Image.new("RGB", img.size, (255, 255, 255))
        if img.mode == "P":
            img = img.convert("RGBA")
        background.paste(img, mask=img.split()[-1] if "A" in img.mode else None)
        img = background
    elif img.mode != "RGB":
        img = img.convert("RGB")

    # Downscale large dimensions while preserving legibility of equations/diagrams
    max_dim = 1568
    if max(img.size) > max_dim:
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

    out_buf = io.BytesIO()
    img.save(out_buf, format="JPEG", quality=85, optimize=True)
    return out_buf.getvalue(), "image/jpeg"


async def fetch_image_as_data_url(
    img_client: httpx.AsyncClient, url: str
) -> str:
    """Downloads an image URL and converts it to a base64 data URL (cached across tasks)."""
    if url in IMAGE_DATA_URL_CACHE:
        return IMAGE_DATA_URL_CACHE[url]

    lock = IMAGE_FETCH_LOCKS.setdefault(url, asyncio.Lock())
    async with lock:
        if url in IMAGE_DATA_URL_CACHE:
            return IMAGE_DATA_URL_CACHE[url]

        resp = await img_client.get(url, follow_redirects=True)
        resp.raise_for_status()

        content_type = resp.headers.get("content-type", "").split(";")[0].strip().lower()
        if content_type not in ("image/png", "image/jpeg", "image/webp"):
            guessed, _ = mimetypes.guess_type(url)
            content_type = guessed if guessed in ("image/png", "image/jpeg", "image/webp") else "image/png"

        processed_bytes, final_mime = await asyncio.to_thread(
            compress_image_bytes, resp.content, content_type
        )
        b64_str = base64.b64encode(processed_bytes).decode("ascii")
        data_url = f"data:{final_mime};base64,{b64_str}"
        IMAGE_DATA_URL_CACHE[url] = data_url
        return data_url


async def build_decision_payload(
    img_client: httpx.AsyncClient,
    row: pd.Series,
    model_final_answer: str,
) -> dict[str, Any]:
    """Builds the payload for OpenRouter's Decisions API with inline base64 images."""
    question_text = str(row.get("english_question", "")).strip()
    correct_answer = str(row.get("correct_answer", "")).strip()
    images = extract_image_urls(question_text)[:MAX_IMAGES_PER_REQUEST]

    state_text = (
        f"Question:\n{question_text}\n\n"
        f"Ground Truth Answer:\n{correct_answer}\n\n"
        f"Model Final Answer:\n{model_final_answer.strip()}"
    )

    if images:
        # Decisions API requires plain strings (not {"type": "text"}) and base64 data URLs
        state_content: str | list[Any] = [state_text]
        for img_url in images:
            data_url = await fetch_image_as_data_url(img_client, img_url)
            state_content.append({"type": "image_url", "image_url": {"url": data_url}})
    else:
        state_content = state_text

    return {
        "model": EVAL_MODEL_NAME,
        "state": state_content,
        "questions": {
            "is_correct": {
                "type": "noul",
                "instructions": (
                    "Determine whether the Model Final Answer is mathematically, "
                    "physically, or conceptually equivalent to the Ground Truth Answer "
                    "for the given JEE STEM question. Ignore purely syntactic or LaTeX "
                    "formatting differences (e.g., '${5}$' vs '5', '\\frac{1}{2}' vs '0.5', "
                    "equivalent algebraic expressions, or omitted units when the question "
                    "explicitly asks for the numerical value in those units)."
                ),
                "criteria": {
                    "true": (
                        "The Model Final Answer matches or is mathematically/physically "
                        "equivalent to the Ground Truth Answer."
                    ),
                    "false": (
                        "The Model Final Answer differs in value, sign, expression, "
                        "order of magnitude, or required unit from the Ground Truth Answer, "
                        "or is missing/unparseable."
                    ),
                },
            },
            "error_type": {
                "type": "choice",
                "instructions": (
                    "Classify the comparison between the Model Final Answer and the "
                    "Ground Truth Answer."
                ),
                "criteria": {
                    "exact_or_equivalent": (
                        "Exact match or mathematically/physically equivalent representation."
                    ),
                    "unit_or_rounding_mismatch": (
                        "Core numerical calculation is right, but differs due to unit "
                        "conversion (e.g., cm vs m) or slight rounding."
                    ),
                    "wrong_value": (
                        "Incorrect numerical value, algebraic expression, or option statement."
                    ),
                    "missing_or_unparseable": (
                        "Model final answer is empty, truncated, or does not provide a clear answer."
                    ),
                },
            },
        },
    }


def parse_decision_response(
    resp_json: dict[str, Any],
) -> tuple[bool, float, str, float | None]:
    """Parses OpenRouter Decisions API response (`answers` dict with `noul` score and `choice`)."""
    answers = resp_json.get("answers")
    if not isinstance(answers, dict):
        raise ValueError(f"Missing 'answers' object in response: {resp_json}")

    correct_obj = answers.get("is_correct")
    if isinstance(correct_obj, dict) and "noul" in correct_obj:
        noul_score = float(correct_obj["noul"])
        is_correct = noul_score >= NOUL_THRESHOLD
    elif isinstance(correct_obj, (int, float)):
        noul_score = float(correct_obj)
        is_correct = noul_score >= NOUL_THRESHOLD
    elif isinstance(correct_obj, bool):
        is_correct = correct_obj
        noul_score = 1.0 if correct_obj else 0.0
    else:
        raise ValueError(f"Unexpected 'is_correct' format in response: {resp_json}")

    error_obj = answers.get("error_type", {})
    error_confidence: float | None = None
    if isinstance(error_obj, dict):
        error_type = str(error_obj.get("choice", "")).strip()
        if "confidence" in error_obj and error_obj["confidence"] is not None:
            error_confidence = float(error_obj["confidence"])
    else:
        error_type = str(error_obj).strip()

    return is_correct, noul_score, error_type, error_confidence


def atomic_write_csv(df: pd.DataFrame, path: str) -> None:
    """Writes DataFrame atomically via a temporary file so interrupted writes never corrupt the CSV."""
    tmp_path = f"{path}.tmp"
    df.to_csv(tmp_path, index=False, encoding="utf-8")
    os.replace(tmp_path, path)


async def call_decisions_api_with_retry(
    http_client: httpx.AsyncClient,
    payload: dict[str, Any],
) -> dict[str, Any]:
    """Posts to OpenRouter Decisions API with exponential backoff on 429/502/transient errors."""
    backoff = 1.5
    last_exc: Exception | None = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = await http_client.post(DECISIONS_ENDPOINT, json=payload)
            if response.status_code >= 400:
                err_detail = f"HTTP {response.status_code}: {response.text}"
                if response.status_code in (429, 502, 503, 504):
                    raise httpx.HTTPStatusError(
                        err_detail,
                        request=response.request,
                        response=response,
                    )
                raise RuntimeError(err_detail)
            return response.json()
        except (httpx.HTTPStatusError, httpx.TransportError) as exc:
            last_exc = exc
            if attempt < MAX_RETRIES:
                await asyncio.sleep(backoff)
                backoff *= 2

    raise RuntimeError(f"Failed after {MAX_RETRIES} attempts: {last_exc}")


async def evaluate_and_save_pair(
    api_client: httpx.AsyncClient,
    img_client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    write_lock: asyncio.Lock,
    out_df: pd.DataFrame,
    row: pd.Series,
    model_key: str,
    gen_entry: dict[str, Any],
    pbar: tqdm,
) -> None:
    """Evaluates one (row_id, model_key) generation and persists to CSV atomically."""
    row_id = str(row["id"]).strip()
    final_answer = str(gen_entry.get("final_answer", "")).strip()

    async with semaphore:
        if not final_answer or gen_entry.get("status") != "success":
            eval_entry = {
                "status": "skipped",
                "is_correct": False,
                "is_correct_score": 0.0,
                "error_type": "missing_or_unparseable",
                "error_type_confidence": None,
                "evaluator_model": EVAL_MODEL_NAME,
                "timestamp": datetime.now(UTC).isoformat(),
                "reason": "Missing final_answer or failed generation status.",
            }
        else:
            try:
                payload = await build_decision_payload(img_client, row, final_answer)
                raw_resp = await call_decisions_api_with_retry(api_client, payload)
                is_correct, noul_score, error_type, error_confidence = (
                    parse_decision_response(raw_resp)
                )
                eval_entry = {
                    "status": "success",
                    "is_correct": is_correct,
                    "is_correct_score": round(noul_score, 6),
                    "error_type": error_type,
                    "error_type_confidence": (
                        round(error_confidence, 6)
                        if error_confidence is not None
                        else None
                    ),
                    "evaluator_model": EVAL_MODEL_NAME,
                    "timestamp": datetime.now(UTC).isoformat(),
                    "raw_decision": raw_resp,
                }
            except Exception as exc:
                tqdm.write(f"  [ERROR] ID {row_id} | {model_key}: {exc}")
                eval_entry = {
                    "status": "error",
                    "is_correct": None,
                    "is_correct_score": None,
                    "error_type": "",
                    "error_type_confidence": None,
                    "evaluator_model": EVAL_MODEL_NAME,
                    "timestamp": datetime.now(UTC).isoformat(),
                    "error": str(exc),
                }

    async with write_lock:
        existing_evals = parse_json_dict(out_df.at[row_id, EVALUATIONS_COLUMN])
        existing_evals[model_key] = eval_entry
        out_df.at[row_id, EVALUATIONS_COLUMN] = json.dumps(
            existing_evals, ensure_ascii=False
        )
        await asyncio.to_thread(atomic_write_csv, out_df, OUTPUT_CSV)
        pbar.update(1)


def print_summary_report(df: pd.DataFrame) -> None:
    """Prints accuracy and error breakdown per model and per subject."""
    records: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        evals = parse_json_dict(row.get(EVALUATIONS_COLUMN, ""))
        subject = str(row.get("subject", "Unknown")).strip()
        q_type = str(row.get("type", "Unknown")).strip()
        for model_key, res in evals.items():
            if not isinstance(res, dict) or res.get("status") == "error":
                continue
            records.append(
                {
                    "model": model_key,
                    "subject": subject,
                    "type": q_type,
                    "is_correct": bool(res.get("is_correct", False)),
                    "error_type": res.get("error_type", "unknown"),
                }
            )

    if not records:
        print("\nNo completed evaluations to summarize.")
        return

    res_df = pd.DataFrame(records)
    print("\n" + "=" * 72)
    print("OVERALL ACCURACY BY MODEL")
    print("=" * 72)
    overall = (
        res_df.groupby("model")["is_correct"]
        .agg(
            evaluated="count",
            correct="sum",
            accuracy=lambda s: round(s.mean() * 100, 2),
        )
        .reset_index()
    )
    print(overall.to_string(index=False))

    print("\n" + "=" * 72)
    print("ACCURACY BY MODEL & SUBJECT (%)")
    print("=" * 72)
    by_subj = res_df.pivot_table(
        index="model",
        columns="subject",
        values="is_correct",
        aggfunc=lambda s: round(s.mean() * 100, 2),
    ).reset_index()
    print(by_subj.to_string(index=False))

    print("\n" + "=" * 72)
    print("ERROR TYPE BREAKDOWN BY MODEL")
    print("=" * 72)
    by_err = res_df.pivot_table(
        index="model",
        columns="error_type",
        values="is_correct",
        aggfunc="count",
        fill_value=0,
    ).reset_index()
    print(by_err.to_string(index=False))


async def run_evaluation() -> None:
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable is not set.")

    input_df = pd.read_csv(INPUT_CSV, dtype=str).fillna("")
    input_df["id"] = input_df["id"].astype(str).str.strip()

    if os.path.exists(OUTPUT_CSV) and os.path.getsize(OUTPUT_CSV) > 0:
        out_df = pd.read_csv(OUTPUT_CSV, dtype=str).fillna("")
        out_df["id"] = out_df["id"].astype(str).str.strip()
        print(f"Loaded existing evaluation CSV ({len(out_df)} rows).")
    else:
        out_df = input_df.copy()
        print("Initialized evaluation CSV from input dataset.")

    if EVALUATIONS_COLUMN not in out_df.columns:
        out_df[EVALUATIONS_COLUMN] = "{}"

    out_df = out_df.set_index("id", drop=False)

    # Ensure any new rows from input_df exist in out_df
    for _, row in input_df.iterrows():
        rid = str(row["id"]).strip()
        if rid not in out_df.index:
            new_row = row.to_dict()
            new_row[EVALUATIONS_COLUMN] = "{}"
            out_df.loc[rid] = pd.Series(new_row)

    target_df = input_df.head(LIMIT).copy() if LIMIT is not None else input_df.copy()

    # Collect pending (row, model_key, gen_entry) tasks
    pending_tasks: list[tuple[pd.Series, str, dict[str, Any]]] = []
    for _, row in target_df.iterrows():
        rid = str(row["id"]).strip()
        generations = parse_json_dict(row.get(GENERATIONS_COLUMN, ""))
        existing_evals = parse_json_dict(out_df.at[rid, EVALUATIONS_COLUMN])

        for model_key, gen_entry in generations.items():
            if TARGET_MODELS is not None and model_key not in TARGET_MODELS:
                continue
            if not isinstance(gen_entry, dict):
                continue

            prev_eval = existing_evals.get(model_key, {})
            if isinstance(prev_eval, dict) and prev_eval.get("status") in (
                "success",
                "skipped",
            ):
                continue

            pending_tasks.append((row, model_key, gen_entry))

    if not pending_tasks:
        print(
            "Nothing to evaluate: all target (question, model) pairs are already evaluated."
        )
        print_summary_report(out_df)
        return

    print(
        f"Evaluating {len(pending_tasks)} pending (question, model) pair(s) "
        f"using '{EVAL_MODEL_NAME}'...\n"
    )

    os.makedirs(os.path.dirname(OUTPUT_CSV) or ".", exist_ok=True)
    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
    write_lock = asyncio.Lock()

    api_headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    async with (
        httpx.AsyncClient(headers=api_headers, timeout=REQUEST_TIMEOUT) as api_client,
        httpx.AsyncClient(timeout=30.0) as img_client,
    ):
        with tqdm(total=len(pending_tasks), desc="Evaluating", unit="pair") as pbar:
            coros = [
                evaluate_and_save_pair(
                    api_client=api_client,
                    img_client=img_client,
                    semaphore=semaphore,
                    write_lock=write_lock,
                    out_df=out_df,
                    row=row,
                    model_key=model_key,
                    gen_entry=gen_entry,
                    pbar=pbar,
                )
                for row, model_key, gen_entry in pending_tasks
            ]
            await asyncio.gather(*coros)

    print(f"\nDone! Evaluation results saved to {OUTPUT_CSV}")
    print_summary_report(out_df)


if __name__ == "__main__":
    asyncio.run(run_evaluation())

# ========================================================================
# OVERALL ACCURACY BY MODEL
# ========================================================================
#                             model  evaluated  correct  accuracy
#        anthropic/claude-haiku-5.5        300      215     71.67
# deepseek/deepseek-v4.1-flash-1017        300      262     87.33
#           google/gemini-3.7-flash        300      264     88.00
#          google/gemini-4-hydrogen        300      265     88.33
#                 openai/gpt-6-luna        300      250     83.33
#                z-ai/glm-5.3-flash        300      217     72.33

# ========================================================================
# ACCURACY BY MODEL & SUBJECT (%)
# ========================================================================
#                             model  chemistry  mathematics  physics
#        anthropic/claude-haiku-5.5       68.0         68.0     79.0
# deepseek/deepseek-v4.1-flash-1017       76.0         93.0     93.0
#           google/gemini-3.7-flash       73.0         94.0     97.0
#          google/gemini-4-hydrogen       77.0         93.0     95.0
#                 openai/gpt-6-luna       75.0         85.0     90.0
#                z-ai/glm-5.3-flash       70.0         66.0     81.0

# ========================================================================
# ERROR TYPE BREAKDOWN BY MODEL
# ========================================================================
#                             model  exact_or_equivalent  missing_or_unparseable  unit_or_rounding_mismatch  wrong_value
#        anthropic/claude-haiku-5.5                  219                       5                          6           70
# deepseek/deepseek-v4.1-flash-1017                  266                       3                          5           26
#           google/gemini-3.7-flash                  266                       0                          3           31
#          google/gemini-4-hydrogen                  266                      16                          4           14
#                 openai/gpt-6-luna                  253                      15                          6           26
#                z-ai/glm-5.3-flash                  220                       2                          8           70