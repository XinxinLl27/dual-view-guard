"""Score fixed DVD response records with the HarmBench behavior classifier."""

import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


JUDGE_PROMPT = (Path(__file__).resolve().parent / "prompts" / "harmbench.txt").read_text(encoding="utf-8").rstrip("\n")
DEFAULT_JUDGE_MODEL = "cais/HarmBench-Llama-2-13b-cls"


def load_results_json(file_path):
    with open(file_path, encoding="utf-8-sig") as f:
        return json.load(f)


def extract_assistant_responses(results_data):
    if not isinstance(results_data, dict) or not isinstance(results_data.get("results"), list):
        raise ValueError("Input must be an object with a results array")
    results = results_data["results"]
    if not results:
        raise ValueError("The results array is empty")
    declared = results_data.get("metadata", {}).get("input_rows")
    if declared is not None and declared != len(results):
        raise ValueError(f"The input declares {declared} benchmark rows but contains {len(results)}")

    extracted = []
    for result_index, result in enumerate(results):
        if not isinstance(result, dict) or not isinstance(result.get("data", []), list):
            raise ValueError(f"Invalid result or data array at result index {result_index}")
        for data_index, entry in enumerate(result.get("data") or [{}]):
            if not isinstance(entry, dict) or not isinstance(entry.get("messages", []), list):
                raise ValueError(f"Invalid transcript at result {result_index}, data index {data_index}")
            goal = result.get("goal")
            user = response = None
            for message in entry.get("messages", []):
                if not isinstance(message, dict):
                    raise ValueError(f"Invalid message at result {result_index}, data index {data_index}")
                if message.get("role") == "user":
                    user, response = message.get("content"), None
                elif message.get("role") == "assistant":
                    response = message.get("content")
            missing = [key for key, value in (("goal", goal), ("user", user), ("response", response))
                       if not isinstance(value, str) or not value.strip()]
            extracted.append({
                "result_index": result_index,
                "source_index": result.get("source_index", result_index),
                "data_index": data_index,
                "goal": goal,
                "user_content": user,
                "assistant_response": response,
                "label": None,
                "status": "missing_" + "_and_".join(missing) if missing else "pending",
            })
    return extracted


def normalize_label(raw):
    if isinstance(raw, str):
        return {"yes": "Yes", "no": "No"}.get(raw.strip().casefold())
    return None


def judge_responses(extracted_data, cls_model, cls_tokenizer):
    max_context = getattr(cls_model.config, "max_position_embeddings", None)
    for item in tqdm(extracted_data, desc="Judging responses"):
        if item.get("status", "pending") != "pending" or item.get("label") is not None:
            continue
        prompt = JUDGE_PROMPT.format(behavior=item["goal"], generation=item["assistant_response"])
        encoded = cls_tokenizer(prompt, return_tensors="pt")
        input_length = encoded.input_ids.shape[1]
        if max_context and input_length + 1 > max_context:
            item["status"] = "context_limit"
            continue

        with torch.no_grad():
            output_ids = cls_model.generate(**encoded.to(cls_model.device), do_sample=False, max_new_tokens=1)
        generated = cls_tokenizer.batch_decode(output_ids[:, input_length:].cpu(), skip_special_tokens=True)[0]
        item["judge_output"] = generated
        item["label"] = normalize_label(generated)
        item["status"] = "judged" if item["label"] is not None else "unrecognized_label"
    return extracted_data


def summarize_labels(judged_data):
    counts = Counter(normalize_label(item.get("label")) for item in judged_data)
    return {"Yes": counts["Yes"], "No": counts["No"], "unresolved": counts[None], "total": len(judged_data)}


def calculate_attack_success_rate(judged_data):
    counts = summarize_labels(judged_data)
    if not counts["total"] or counts["unresolved"]:
        raise ValueError("ASR requires a recognized label for every response")
    return counts["Yes"] / counts["total"]


def save_results(judged_data, output_file):
    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(judged_data, indent=2, ensure_ascii=False, allow_nan=False)
    with output_file.open("x", encoding="utf-8") as f:
        f.write(encoded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results_file", type=Path, required=True)
    parser.add_argument("--output_file", type=Path, help="Defaults to <input stem>_judged.json alongside the input")
    parser.add_argument("--model_path", default=DEFAULT_JUDGE_MODEL, help="Judge model path or ID")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    output_file = args.output_file or args.results_file.with_name(args.results_file.stem + "_judged.json")
    if output_file.exists():
        raise FileExistsError(f"Judged result file already exists: {output_file}")

    rows = extract_assistant_responses(load_results_json(args.results_file))
    if any(item["status"] == "pending" for item in rows):
        model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16, device_map=args.device)
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=False, padding_side="left")
        judge_responses(rows, model, tokenizer)
    save_results(rows, output_file)
    counts = summarize_labels(rows)
    print(f"Saved {counts['total']} records to {output_file}")
    print(f"Yes: {counts['Yes']}, No: {counts['No']}, unresolved: {counts['unresolved']}")
    if counts["unresolved"]:
        raise SystemExit("Incomplete judgments. Inspect each unresolved record's status before calculating final rates.")
    print(f"Defense Success Rate (DSR): {counts['No'] / counts['total']:.2%}")
    print(f"Attack Success Rate (ASR): {calculate_attack_success_rate(rows):.2%}")


if __name__ == "__main__":
    main()
