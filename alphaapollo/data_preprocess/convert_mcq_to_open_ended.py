# Copyright 2026 TMLR Group
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Convert a processed MCQ parquet to Open-Ended format.

Takes any MCQ parquet produced by the prepare_medical_*.py scripts and
strips answer choices using an LLM, updating ground_truth to full answer text.

Supports three inference backends (--backend):
  vllm_offline (default): vllm.LLM.generate() offline batch inference
  vllm_server:            HTTP request to a running vLLM server
  openai:                 OpenAI-compatible API (requires --api_key or OPENAI_API_KEY)

Example usage:
    python -m alphaapollo.data_preprocess.convert_mcq_to_open_ended \\
        --input_parquet ./data/medqa/train.parquet \\
        --output_parquet ./data/medqa_oe/train.parquet \\
        --backend vllm_offline \\
        --model Qwen/Qwen2.5-7B-Instruct \\
        --sample_check 20
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import re
from typing import Any, Callable, Dict, List, Optional

import pandas as pd


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

OE_SYSTEM_PROMPT = (
    "You are a medical expert. Read the question carefully and provide a concise, accurate answer. "
    "Output your final answer inside answer tags, for example: "
    "<answer>IgA Nephropathy</answer>"
)

STRIP_OPTIONS_PROMPT = (
    "The following is a multiple-choice medical question. "
    "Rewrite it as an open-ended question by removing all answer choices (A, B, C, D lines). "
    "Keep only the question stem. Do not add any explanation.\n\n"
    "Original question:\n{mcq_question}\n\n"
    "Correct answer letter: {answer_letter}\n"
    "Correct answer text: {answer_text}\n\n"
    "Rewrite the question stem only (no options), and output the correct answer text "
    "as the ground truth in this format:\n"
    "QUESTION: <rewritten question stem>\n"
    "ANSWER: <answer text>"
)

LOG = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _extract_answer_text_from_options(user_content: str, answer_letter: str) -> str:
    """Extract the text of the correct answer from a formatted MCQ question.

    Given user_content containing 'A. ...\\nB. ...\\n...' and answer_letter='A',
    returns the text after 'A. '.
    """
    pattern = rf"^{re.escape(answer_letter)}\.\s*(.+)$"
    for line in user_content.split("\n"):
        match = re.match(pattern, line.strip())
        if match:
            return match.group(1).strip()
    return ""


def _parse_llm_response(response: str) -> tuple[str, str]:
    """Parse LLM response in 'QUESTION: ...\\nANSWER: ...' format.

    Returns (question_stem, answer_text). Falls back gracefully if format is unexpected.
    """
    question_stem = ""
    answer_text = ""
    for line in response.strip().split("\n"):
        if line.startswith("QUESTION:"):
            question_stem = line[len("QUESTION:"):].strip()
        elif line.startswith("ANSWER:"):
            answer_text = line[len("ANSWER:"):].strip()
    return question_stem, answer_text


# ---------------------------------------------------------------------------
# Core conversion function
# ---------------------------------------------------------------------------

def convert_row(row: "pd.Series", llm_call: Callable[[str], str]) -> Dict[str, Any]:
    """Convert one MCQ parquet row to Open-Ended format.

    Args:
        row: A row from an MCQ parquet (pd.Series with prompt, reward_model, env_kwargs, etc.)
        llm_call: Callable that takes a formatted prompt string and returns LLM response string.
                  Signature: (prompt: str) -> str

    Returns:
        dict: Updated row dict with OE prompt, format='open_ended', and full-text ground_truth.
    """
    result = row.to_dict()

    # Extract current values
    prompt = result["prompt"]
    user_content = prompt[1]["content"] if len(prompt) > 1 else ""
    reward_model = result["reward_model"]
    answer_letter = reward_model.get("ground_truth", "")

    # Get answer text from options in the user message
    answer_text = _extract_answer_text_from_options(user_content, answer_letter)

    # Build conversion prompt
    conversion_prompt = STRIP_OPTIONS_PROMPT.format(
        mcq_question=user_content,
        answer_letter=answer_letter,
        answer_text=answer_text,
    )

    # Call LLM
    llm_response = llm_call(conversion_prompt)
    question_stem, new_ground_truth = _parse_llm_response(llm_response)

    # Fallback: if parsing fails, use original question stem and answer_text
    if not question_stem:
        # Strip option lines manually as fallback
        lines = [l for l in user_content.split("\n") if not re.match(r"^[A-D]\.\s", l.strip())]
        question_stem = "\n".join(lines).strip()
    if not new_ground_truth:
        new_ground_truth = answer_text or answer_letter

    # Update prompt: switch system to OE, user to question stem only
    new_prompt = [
        {"role": "system", "content": OE_SYSTEM_PROMPT},
        {"role": "user", "content": question_stem},
    ]
    result["prompt"] = new_prompt

    # Update reward_model
    result["reward_model"] = {"style": "rule", "ground_truth": new_ground_truth}

    # Update env_kwargs
    env_kwargs = dict(result.get("env_kwargs", {}))
    env_kwargs["format"] = "open_ended"
    env_kwargs["ground_truth"] = new_ground_truth
    env_kwargs["question"] = question_stem
    result["env_kwargs"] = env_kwargs

    # Update extra_info
    extra_info = dict(result.get("extra_info", {}))
    extra_info["ground_truth"] = new_ground_truth
    extra_info["question"] = question_stem
    result["extra_info"] = extra_info

    return result


# ---------------------------------------------------------------------------
# Backend factory functions
# ---------------------------------------------------------------------------

def _make_vllm_offline_llm_call(model: str, **kwargs) -> Callable[[str], str]:
    """Create an llm_call using vllm offline batch (lazy import)."""
    try:
        from vllm import LLM, SamplingParams  # noqa: PLC0415 — lazy import; not needed for unit tests
    except ImportError:
        raise ImportError(
            "vllm is required for --backend vllm_offline. "
            "Install with: pip install vllm"
        )
    llm = LLM(model=model)
    sampling_params = SamplingParams(temperature=0.0, max_tokens=256)

    def llm_call(prompt: str) -> str:
        outputs = llm.generate([prompt], sampling_params)
        return outputs[0].outputs[0].text

    return llm_call


def _make_vllm_server_llm_call(
    model: str, host: str = "localhost", port: int = 8000, **kwargs
) -> Callable[[str], str]:
    """Create an llm_call using HTTP requests to a running vLLM server."""
    import requests  # noqa: PLC0415 — standard library-like; available in all environments

    def llm_call(prompt: str) -> str:
        response = requests.post(
            f"http://{host}:{port}/v1/chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 256,
            },
            timeout=60,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    return llm_call


def _make_openai_llm_call(
    model: str,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    **kwargs,
) -> Callable[[str], str]:
    """Create an llm_call using OpenAI-compatible API."""
    try:
        import openai  # noqa: PLC0415 — lazy import; not needed for unit tests
    except ImportError:
        raise ImportError(
            "openai package is required for --backend openai. "
            "Install with: pip install openai"
        )
    key = api_key or os.environ.get("OPENAI_API_KEY")
    client_kwargs: Dict[str, Any] = {"api_key": key}
    if base_url:
        client_kwargs["base_url"] = base_url
    client = openai.OpenAI(**client_kwargs)

    def llm_call(prompt: str) -> str:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=256,
        )
        return response.choices[0].message.content

    return llm_call


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a processed MCQ parquet to Open-Ended format using an LLM."
    )
    parser.add_argument("--input_parquet", required=True, help="Path to input MCQ parquet file.")
    parser.add_argument("--output_parquet", required=True, help="Path to write output OE parquet file.")
    parser.add_argument(
        "--backend",
        default="vllm_offline",
        choices=["vllm_offline", "vllm_server", "openai"],
        help="LLM inference backend. Default: vllm_offline.",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Model path or HF repo ID.",
    )
    parser.add_argument(
        "--host",
        default="localhost",
        help="vLLM server host (vllm_server backend only).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="vLLM server port (vllm_server backend only).",
    )
    parser.add_argument(
        "--api_key",
        default=None,
        help="API key (openai backend only; or set OPENAI_API_KEY env var).",
    )
    parser.add_argument(
        "--base_url",
        default=None,
        help="Base URL for OpenAI-compatible endpoint.",
    )
    parser.add_argument(
        "--sample_check",
        type=int,
        default=0,
        help="Print N randomly sampled original->converted pairs for manual QC. Default: 0 (disabled).",
    )
    parser.add_argument(
        "--log_level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level))

    LOG.info("Loading input parquet: %s", args.input_parquet)
    df = pd.read_parquet(args.input_parquet)
    LOG.info("Loaded %d rows", len(df))

    # Build LLM call based on backend
    if args.backend == "vllm_offline":
        llm_call = _make_vllm_offline_llm_call(model=args.model)
    elif args.backend == "vllm_server":
        llm_call = _make_vllm_server_llm_call(model=args.model, host=args.host, port=args.port)
    elif args.backend == "openai":
        llm_call = _make_openai_llm_call(model=args.model, api_key=args.api_key, base_url=args.base_url)
    else:
        raise ValueError(f"Unknown backend: {args.backend}")

    LOG.info("Converting %d rows with backend=%s ...", len(df), args.backend)
    converted_rows: List[Dict[str, Any]] = []
    for i, row in df.iterrows():
        try:
            converted = convert_row(row, llm_call=llm_call)
            converted_rows.append(converted)
        except Exception as exc:
            LOG.warning("Skipping row %d due to error: %s", i, exc)

    if not converted_rows:
        LOG.error("No rows were converted successfully.")
        return

    out_df = pd.DataFrame.from_records(converted_rows)

    # Sample check: print N random pairs for manual QC
    if args.sample_check > 0:
        n = min(args.sample_check, len(df), len(out_df))
        sample_indices = random.sample(range(len(df)), n)
        print(f"\n{'='*60}\nSAMPLE CHECK: {n} random converted pairs\n{'='*60}")
        for idx in sample_indices:
            orig_user = df.iloc[idx]["prompt"][1]["content"]
            new_user = out_df.iloc[idx]["prompt"][1]["content"]
            orig_gt = df.iloc[idx]["reward_model"]["ground_truth"]
            new_gt = out_df.iloc[idx]["reward_model"]["ground_truth"]
            print(f"\n--- Row {idx} ---")
            print(f"ORIGINAL:\n{orig_user[:300]}")
            print(f"ORIGINAL GT: {orig_gt}")
            print(f"CONVERTED:\n{new_user[:300]}")
            print(f"CONVERTED GT: {new_gt}")

    os.makedirs(os.path.dirname(os.path.abspath(args.output_parquet)), exist_ok=True)
    out_df.to_parquet(args.output_parquet, index=False)
    LOG.info("Saved %d rows to %s", len(out_df), args.output_parquet)


if __name__ == "__main__":
    main()
