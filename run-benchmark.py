import asyncio
import json
import os
import re
from datetime import UTC, datetime
from typing import Any

import instructor
import pandas as pd
from dotenv import load_dotenv
from openai import AsyncOpenAI
from pydantic import BaseModel, Field
from tqdm.asyncio import tqdm

load_dotenv()

# ==============================================================================
# CONFIGURATION (Change MODEL_NAME & REASONING_EFFORT per run)
# ==============================================================================
INPUT_CSV = "Data/JEE_sampled_english_100_per_subject.csv"
OUTPUT_CSV = "Data/JEE_benchmark_results.csv"
RESULTS_COLUMN = "model_generations"

MODEL_NAME = os.getenv("OPENROUTER_MODEL", "anthropic/claude-haiku-5.5")
REASONING_EFFORT = (
    "medium"  # Options: "none", "minimal", "low", "medium", "high", "xhigh" (or None)
)
TEMPERATURE = 0.01  # Automatically omitted for OpenAI/Anthropic when REASONING_EFFORT is set

MAX_CONCURRENCY = 25
REQUEST_TIMEOUT = 120.0
MAX_COMPLETION_TOKENS = 24576
MAX_RETRIES = 2  # Instructor automatically retries if Pydantic validation fails
LIMIT = None  # Set to an integer (e.g., 10) for quick testing, or None for all 300 rows

# Regex to extract image URLs (excluding .svg)
IMAGE_URL_REGEX = re.compile(
    r"!\[.*?\]\((https?://[^\s\)]+?\.(?:png|jpg|jpeg|webp))\)|(https?://[^\s\)]+\.(?:png|jpg|jpeg|webp))",
    re.IGNORECASE,
)

# Strictly question-only (no options provided, so always **Answer:** <final value>)
SYSTEM_PROMPT = """You are an expert STEM educator writing short, high-yield JEE solutions for the Superteacher mobile card.
The output is rendered as a compact card, so keep every section brief and scannable.

Output EXACTLY this layout for `explanation_markdown`. Each heading is a markdown heading on its own line. 
Leave one blank line after the heading, and start the content on the next line. 
Never put content on the same line as a heading.

## Concept
One or two short sentences (under 30 words) stating the core idea. For setup or derivation problems, use "## Key setup" instead of "## Concept".

## Formula
The key formula(s) only, one per line, in LaTeX using $...$ (inline) or $$...$$ (display). Omit this section only if no formula applies.

## Steps
1. One short calculation step with LaTeX
2. ...
(3 to 5 numbered steps. Each step is one line showing the working, ending with the intermediate or final result.)

## Answer
**Answer:** <final value>

## Note
One punchy line (under 20 words) with a common mistake or key takeaway.

Rules:
- Solve the question directly from first principles.
- Do NOT add an introduction, a conclusion, code fences, or extra headings inside `explanation_markdown`.
- Keep LaTeX crisp. Use \\text{} for units. Write numbers with units where helpful (e.g., $18\\ \\text{W}$).
- Work out the solution privately. The written steps must be a clean, linear derivation that reaches your final answer directly.
- NEVER write self-corrections or trial attempts (no "wait", "let me re-check", "re-evaluating", "if ... then ...", "discard", or retried values). If a setup seems inconsistent, silently re-derive it before writing.

Also return `final_answer` separately for automated grading.
"""


class ModelSolutionOutput(BaseModel):
    explanation_markdown: str = Field(
        ...,
        description="Complete solution markdown strictly following the Superteacher card layout.",
    )
    final_answer: str = Field(
        ...,
        description="The complete final answer in LaTeX with units where applicable (e.g., '$2.25$' or '$18\\ \\text{W}$').",
    )


def get_effective_model_settings(
    model_name: str, temperature: float | None, reasoning_effort: str | None
) -> dict[str, Any]:
    """Builds provider-safe settings (omits temperature for OpenAI/Anthropic reasoning runs)."""
    model_lower = model_name.lower()
    is_reasoning_active = reasoning_effort is not None and reasoning_effort != "none"
    is_strict_reasoning_provider = model_lower.startswith(("openai/", "anthropic/"))

    settings: dict[str, Any] = {"model": model_name}

    # OpenAI & Anthropic reject custom temperature when reasoning/thinking is enabled
    if temperature is not None and not (is_reasoning_active and is_strict_reasoning_provider):
        settings["temperature"] = temperature

    if reasoning_effort is not None:
        settings["reasoning_effort"] = reasoning_effort

    return settings


def get_instructor_mode(model_name: str) -> instructor.Mode:
    """Selects the best Instructor structured-output mode per model family."""
    model_lower = model_name.lower()
    # Anthropic & OpenAI work reliably with native tool calling; Gemini/DeepSeek/open models work great with JSON_SCHEMA
    if model_lower.startswith(("anthropic/", "openai/")):
        return instructor.Mode.TOOLS
    return instructor.Mode.JSON_SCHEMA


MODEL_SETTINGS = get_effective_model_settings(MODEL_NAME, TEMPERATURE, REASONING_EFFORT)


def parse_json_dict(raw_val: str) -> dict[str, Any]:
    """Safely parses the existing JSON cell into a Python dict."""
    if not raw_val or not str(raw_val).strip():
        return {}
    try:
        parsed = json.loads(str(raw_val))
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def extract_image_urls(text: str) -> list[str]:
    if not text:
        return []
    matches = IMAGE_URL_REGEX.findall(text)
    urls = []
    for m in matches:
        url = m[0] or m[1]
        if url and not url.lower().endswith(".svg") and url not in urls:
            urls.append(url)
    return urls


def build_user_message(row: pd.Series) -> dict[str, Any]:
    """Builds a clean prompt with ONLY the English question (and its images if any). No options, metadata, or answer."""
    q_text = str(row.get("english_question", "")).strip()
    images = extract_image_urls(q_text)

    if not images:
        return {"role": "user", "content": q_text}

    content_parts: list[dict[str, Any]] = [{"type": "text", "text": q_text}]
    for img_url in images:
        content_parts.append({"type": "image_url", "image_url": {"url": img_url}})

    return {"role": "user", "content": content_parts}


def extract_reasoning_and_tokens(response) -> dict[str, Any]:
    """Extracts clean reasoning text and token usage from OpenRouter response."""
    choice = response.choices[0]
    message = choice.message

    reasoning_text = ""
    if getattr(message, "reasoning", None):
        reasoning_text = str(message.reasoning).strip()
    else:
        details = getattr(message, "reasoning_details", None) or []
        reasoning_parts = []
        for item in details:
            if isinstance(item, dict) and item.get("type") == "reasoning.text":
                reasoning_parts.append(item.get("text", ""))
            elif hasattr(item, "type") and item.type == "reasoning.text":
                reasoning_parts.append(getattr(item, "text", ""))
        reasoning_text = "\n".join(reasoning_parts).strip()

    usage = getattr(response, "usage", None)
    usage_dict = {}
    if usage is not None:
        usage_dict = usage.model_dump() if hasattr(usage, "model_dump") else dict(usage)

    reasoning_tokens = None
    completion_details = usage_dict.get("completion_tokens_details") or {}
    if isinstance(completion_details, dict):
        reasoning_tokens = completion_details.get("reasoning_tokens")

    return {
        "reasoning_text": reasoning_text,
        "reasoning_tokens": reasoning_tokens,
        "prompt_tokens": usage_dict.get("prompt_tokens"),
        "completion_tokens": usage_dict.get("completion_tokens"),
        "total_tokens": usage_dict.get("total_tokens"),
        "cost": usage_dict.get("cost"),
    }


def atomic_write_csv(df: pd.DataFrame, path: str) -> None:
    """Writes DataFrame atomically via a temporary file so interrupted writes never corrupt the CSV."""
    tmp_path = f"{path}.tmp"
    df.to_csv(tmp_path, index=False, encoding="utf-8")
    os.replace(tmp_path, path)


async def evaluate_and_save_row(
    client: instructor.AsyncInstructor,
    semaphore: asyncio.Semaphore,
    write_lock: asyncio.Lock,
    out_df: pd.DataFrame,
    input_columns: list[str],
    model_key: str,
    row: pd.Series,
    pbar: tqdm,
) -> pd.DataFrame:
    """Calls OpenRouter via Instructor and writes the updated CSV immediately upon completion."""
    row_id = str(row["id"]).strip()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        build_user_message(row),
    ]

    request_kwargs: dict[str, Any] = {
        "model": MODEL_SETTINGS["model"],
        "messages": messages,
        "max_completion_tokens": MAX_COMPLETION_TOKENS,
        "response_model": ModelSolutionOutput,
        "max_retries": MAX_RETRIES,
        "timeout": REQUEST_TIMEOUT,
    }
    if "temperature" in MODEL_SETTINGS:
        request_kwargs["temperature"] = MODEL_SETTINGS["temperature"]
    if "reasoning_effort" in MODEL_SETTINGS:
        request_kwargs["reasoning_effort"] = MODEL_SETTINGS["reasoning_effort"]

    async with semaphore:
        try:
            parsed_obj, completion = await client.chat.completions.create_with_completion(
                **request_kwargs
            )
            reasoning_info = extract_reasoning_and_tokens(completion)

            new_entry = {
                "status": "success",
                "timestamp": datetime.now(UTC).isoformat(),
                "explanation_markdown": parsed_obj.explanation_markdown.strip(),
                "final_answer": parsed_obj.final_answer,
                "model_settings": MODEL_SETTINGS,
                "usage": {
                    "reasoning_tokens": reasoning_info["reasoning_tokens"],
                    "prompt_tokens": reasoning_info["prompt_tokens"],
                    "completion_tokens": reasoning_info["completion_tokens"],
                    "total_tokens": reasoning_info["total_tokens"],
                    "cost": reasoning_info["cost"],
                },
                "reasoning_text": reasoning_info["reasoning_text"],
            }

        except Exception as e:
            tqdm.write(f"  [ERROR] ID {row_id}: {e}")
            new_entry = {
                "status": "error",
                "timestamp": datetime.now(UTC).isoformat(),
                "explanation_markdown": "",
                "final_answer": "",
                "model_settings": MODEL_SETTINGS,
                "error": str(e),
            }

    async with write_lock:
        if not out_df.empty and row_id in out_df.index:
            existing_evals = parse_json_dict(out_df.at[row_id, RESULTS_COLUMN])
            existing_evals[model_key] = new_entry
            out_df.at[row_id, RESULTS_COLUMN] = json.dumps(
                existing_evals, ensure_ascii=False
            )
        else:
            new_record = {col: row.get(col, "") for col in input_columns}
            new_record[RESULTS_COLUMN] = json.dumps(
                {model_key: new_entry}, ensure_ascii=False
            )
            new_row_df = pd.DataFrame([new_record]).set_index("id", drop=False)
            out_df.loc[row_id] = new_row_df.loc[row_id]

        await asyncio.to_thread(atomic_write_csv, out_df, OUTPUT_CSV)
        pbar.update(1)
        pbar.set_postfix(saved_rows=len(out_df))

    return out_df


async def run_benchmark():
    input_df = pd.read_csv(INPUT_CSV, dtype=str).fillna("")
    input_columns = list(input_df.columns)
    model_key = MODEL_NAME.strip()

    if os.path.exists(OUTPUT_CSV) and os.path.getsize(OUTPUT_CSV) > 0:
        out_df = pd.read_csv(OUTPUT_CSV, dtype=str).fillna("")
        print(f"Loaded existing output CSV ({len(out_df)} processed rows).")
    else:
        out_df = pd.DataFrame(columns=input_columns + [RESULTS_COLUMN])
        print(
            "Initialized empty output CSV (rows will be added incrementally as processed)."
        )

    if RESULTS_COLUMN not in out_df.columns:
        out_df[RESULTS_COLUMN] = "{}"

    completed_ids = set()
    for _, r in out_df.iterrows():
        evals = parse_json_dict(r.get(RESULTS_COLUMN, ""))
        entry = evals.get(model_key, {})
        if isinstance(entry, dict) and entry.get("explanation_markdown", "").strip():
            completed_ids.add(str(r["id"]).strip())

    target_df = input_df.head(LIMIT).copy() if LIMIT is not None else input_df.copy()
    pending_df = target_df[
        ~target_df["id"].astype(str).str.strip().isin(completed_ids)
    ].copy()

    if pending_df.empty:
        print(
            f"Nothing to generate: all {len(target_df)} target sample(s) already have results for '{model_key}'."
        )
        return

    mode = get_instructor_mode(model_key)
    print(
        f"Running '{model_key}' (mode={mode.value}, settings={MODEL_SETTINGS}) "
        f"on {len(pending_df)} remaining question(s) ({len(target_df) - len(pending_df)} already completed)...\n"
    )

    raw_openai_client = AsyncOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
    )
    client = instructor.from_openai(raw_openai_client, mode=mode)

    semaphore = asyncio.Semaphore(MAX_CONCURRENCY)
    write_lock = asyncio.Lock()

    os.makedirs(os.path.dirname(OUTPUT_CSV) or ".", exist_ok=True)

    out_df["id"] = out_df["id"].astype(str).str.strip()
    out_df = out_df.set_index("id", drop=False)

    pending_rows = [row for _, row in pending_df.iterrows()]

    with tqdm(total=len(pending_rows), desc=model_key, unit="q") as pbar:
        tasks = [
            evaluate_and_save_row(
                client=client,
                semaphore=semaphore,
                write_lock=write_lock,
                out_df=out_df,
                input_columns=input_columns,
                model_key=model_key,
                row=row,
                pbar=pbar,
            )
            for row in pending_rows
        ]
        await asyncio.gather(*tasks)

    print(f"\nDone! Results saved to {OUTPUT_CSV}")


if __name__ == "__main__":
    asyncio.run(run_benchmark())