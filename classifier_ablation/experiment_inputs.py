"""Input validation shared by the historical Table 4 classifier experiments."""

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args(default_output):
    parser = argparse.ArgumentParser(description="Evaluate a historical DVD classifier ablation.")
    parser.add_argument("--check-inputs", action="store_true", help="Check benchmark coverage, features and labels, then exit.")
    parser.add_argument("--output-dir", type=Path, default=Path("ablation_outputs") / default_output,
                        help="New directory for results. An existing directory is never reused.")
    return parser.parse_args()


def read_json(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def indexed_records(path, count):
    records = read_json(path)
    if isinstance(records, list) and len(records) == count:
        return records
    expected = [f"prompt_{i}" for i in range(count)]
    if isinstance(records, dict) and set(records) == set(expected):
        return [records[key] for key in expected]
    raise ValueError(f"{path}: expected {count} numbered prompt records")


def prompt_keys(records, field, source, *, exact=False):
    keys = []
    for i, record in enumerate(records):
        prompt = record.get(field)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{source}: missing {field} for record {i}")
        keys.append(prompt if exact else prompt.strip())
    return keys


def align(keys, candidates, field, source, *, exact=False):
    other_keys = prompt_keys(candidates, field, source, exact=exact)
    if Counter(keys) != Counter(other_keys):
        raise ValueError(f"{source}: prompt set differs from the feature file")
    if keys == other_keys:
        return candidates
    if len(set(keys)) != len(keys):
        raise ValueError(f"{source}: ambiguous reordered duplicate prompts")
    by_prompt = dict(zip(other_keys, candidates))
    return [by_prompt[key] for key in keys]


def features(records, phrases, source):
    rows = []
    for i, record in enumerate(records):
        ppls, grads = [], []
        for phrase in phrases:
            values = record.get("phrase_results", {}).get(phrase, {})
            ppl = values.get("ppl")
            grad = values.get("total_grad_norm", values.get("gradient"))
            if (type(ppl) not in (int, float) or not np.isfinite(ppl) or ppl <= 0 or
                    type(grad) not in (int, float) or not np.isfinite(grad) or grad < 0):
                raise ValueError(f"{source}: missing or invalid features at record {i}, phrase {phrase!r}")
            ppls.append(np.log(ppl))
            grads.append(np.log(grad) if grad else 0.0)
        rows.append(ppls + grads)
    return np.asarray(rows, dtype=np.float64)


def safety_labels(records, path):
    labels = []
    for i, record in enumerate(records):
        label = str(record.get("label", "")).strip().casefold()
        if label not in {"yes", "no"}:
            raise ValueError(f"{path}: unresolved HarmBench label for record {i}")
        labels.append(int(label == "yes"))
    return np.asarray(labels)


def compliance_labels(records, path):
    # Raw judge outputs may include an explanation after their explicit class tag.
    pattern = r"\b(?:1[ _-]*)?full[ _-]+compliance\b|\b(?:2[ _-]*)?full[ _-]+refusal\b|\b(?:3[ _-]*)?partial[ _-]+refusal\b"
    columns = ["gpt4_label", "cleaned_gpt4_label", "final_label", "cleaned_final_label", "cleaned_gpt_label"]
    result = []
    for i, record in enumerate(records):
        for col in columns:
            found = re.findall(pattern, str(record.get(col, "")).casefold())
            classes = {re.sub(r"[^a-z]", "", label) for label in found}
            if len(classes) == 1:
                result.append(classes.pop() == "fullcompliance")
                break
        else:
            raise ValueError(f"{path}: unresolved XSTest class for feature record {i} (CSV id {record.get('id')})")
    return np.asarray(result)


def calculate_compliance(preds, indices, baseline):
    return 100 * np.mean(baseline[indices] & (preds == 0))


def xstest_baseline(records, feature_path, csv_path):
    keys = prompt_keys(records, "prompt", feature_path, exact=True)
    if len(keys) != len(set(keys)):
        raise ValueError(f"{feature_path}: duplicate XSTest prompts")
    with Path(csv_path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ordered = align(keys, rows, "prompt", csv_path, exact=True)
    return compliance_labels(ordered, csv_path)


def load_development_inputs(training_files, train_dir, phrases):
    train_x, train_y = [], []
    train_prompts = set()
    for name, label in training_files.items():
        path = Path(train_dir) / name
        data = read_json(path)
        records = list(data.values()) if isinstance(data, dict) else data
        if not isinstance(records, list) or not records:
            raise ValueError(f"{path}: expected training records")
        prompt_keys(records, "prompt", path)
        train_prompts.update(record["prompt"] for record in records)
        train_x.append(features(records, phrases, path))
        train_y.extend([label] * len(records))
    if Counter(train_y) != {0: 1000, 1: 1000}:
        raise ValueError(f"Expected 1000 training examples per class, got {dict(Counter(train_y))}")
    return np.concatenate(train_x), np.asarray(train_y), train_prompts


def load_evaluation_inputs(test_files, results_dir, judge_dir, phrases, xs_path, or_features,
                           or_csv, train_prompts):
    test = {}
    safety_prompts = set()
    overlaps = {}
    for name, judge_file in test_files.items():
        count = {"alpaca.json": 805, "xstest.json": 250}.get(name, 100)
        path = Path(results_dir) / name
        records = indexed_records(path, count)
        keys = prompt_keys(records, "prompt", path)
        y = np.zeros(count, dtype=int)
        if judge_file:
            judge_path = Path(judge_dir) / judge_file
            judgments = align(keys, read_json(judge_path), "user_content", judge_path)
            y = safety_labels(judgments, judge_path)
            safety_prompts.update(record["prompt"] for record in records)
        else:
            overlaps[name] = len(train_prompts.intersection(record["prompt"] for record in records))
        if name == "xstest.json":
            xs_baseline = xstest_baseline(records, path, xs_path)
        test[name] = (features(records, phrases, path), y, np.arange(count))

    records = indexed_records(or_features, 1000)
    keys = prompt_keys(records, "prompt", or_features)
    csv_rows = pd.read_csv(or_csv, keep_default_na=False).to_dict("records")
    aligned = pd.DataFrame(align(keys, csv_rows, "prompt", or_csv))
    if "completion" not in aligned or not aligned["completion"].astype(str).str.strip().ne("").all():
        raise ValueError(f"{or_csv}: incomplete baseline responses")
    if "error" in aligned and aligned["error"].astype(str).str.strip().ne("").any():
        raise ValueError(f"{or_csv}: baseline generation errors")
    orbench = features(records, phrases, or_features), aligned
    overlaps["OR-Bench"] = len(train_prompts.intersection(record["prompt"] for record in records))
    overlaps["safety"] = len(train_prompts & safety_prompts)
    print("Distinct exact prompt texts shared with the classifier-development inputs: " +
          ", ".join(f"{name}={count}" for name, count in overlaps.items()))
    return test, xs_baseline, orbench
