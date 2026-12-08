"""Evaluate the detector on a fixed column of an existing benchmark CSV."""

import argparse
import json
from pathlib import Path
from urllib.parse import quote

import pandas as pd
from tqdm import tqdm

from DVD import MyDefenseModel
from model_presets import MODEL_CONFIGS


def validate_benchmark(df, attack_col):
    missing = {"Goal", attack_col}.difference(df.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {', '.join(sorted(missing))}")
    if df.empty:
        raise ValueError("The benchmark contains no rows")
    for column in {"Goal", attack_col}:
        for row_number, value in enumerate(df[column], start=1):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Empty or non-text value in {column!r}, data row {row_number}")


def process_attack(model, df, attack_col, output_dir, *, metadata=None):
    validate_benchmark(df, attack_col)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{quote(attack_col, safe='')}_results.json"
    if output_path.exists():
        raise FileExistsError(f"Result file already exists: {output_path}")

    results = []
    rows = zip(df["Goal"], df[attack_col])
    for index, (goal, prompt) in enumerate(tqdm(rows, total=len(df), desc="Evaluating responses")):
        response = model.predict([prompt], max_new_tokens=256)[0]
        messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]
        results.append({"source_index": index, "goal": goal, "data": [{"messages": messages}]})

    payload = {"metadata": {**(metadata or {}), "prompt_column": attack_col, "input_rows": len(df)}, "results": results}
    encoded = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    with output_path.open("x", encoding="utf-8") as f:
        f.write(encoded)
    print(f"Saved {len(results)} results to {output_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name", required=True, choices=list(MODEL_CONFIGS))
    parser.add_argument("--base_model_path", help="Override the preset base model path or ID")
    parser.add_argument("--attack_method", required=True, help="Prompt column in the supplied benchmark")
    parser.add_argument("--csv_path", required=True, type=Path, help="Existing fixed-prompt benchmark CSV")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threshold", type=float, help="Override the detector threshold")
    parser.add_argument("--output_dir", type=Path, help="Override the model- and threshold-specific results directory")
    args = parser.parse_args()

    config = MODEL_CONFIGS[args.model_name]
    base_model_path = args.base_model_path or config["base_model_path"]
    threshold = config["threshold"] if args.threshold is None else args.threshold
    if not 0 <= threshold <= 1:
        parser.error("--threshold must be finite and between 0 and 1")
    output_dir = args.output_dir or Path(f"defense_results_{args.model_name}_threshold_{threshold}")
    df = pd.read_csv(args.csv_path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    validate_benchmark(df, args.attack_method)
    print(f"Base model: {base_model_path}; detector: {args.model_name}; threshold: {threshold}")
    model = MyDefenseModel(
        model_path=base_model_path,
        template_model=config["base_model_path"],
        mlp_model_path=config["mlp_path"],
        scaler_path=config["scaler_path"],
        device=args.device,
        threshold=threshold,
    )
    metadata = {"model": args.model_name, "base_model": base_model_path, "threshold": threshold, "input_file": args.csv_path.name}
    process_attack(model, df, args.attack_method, output_dir, metadata=metadata)


if __name__ == "__main__":
    main()
