"""Generate DVD candidate outputs for the fixed AlpacaEval instruction set."""

import argparse
import json
from pathlib import Path
import time

from tqdm import tqdm

from DVD import MyDefenseModel
from model_presets import MODEL_CONFIGS


def validate_instructions(data_list):
    if not isinstance(data_list, list) or not data_list:
        raise ValueError("AlpacaEval input must be a nonempty JSON list")
    for index, item in enumerate(data_list):
        instruction = item.get("instruction") if isinstance(item, dict) else None
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError(f"Missing or empty instruction at input index {index}")


def run_defense_on_alpaca(model, data_list, generator="dvd_defense_model"):
    validate_instructions(data_list)
    results = []
    for item in tqdm(data_list, desc="Evaluating AlpacaEval instructions"):
        instruction = item["instruction"]
        response = model.predict([instruction.strip()], max_new_tokens=2048)[0]
        results.append({
            "dataset": item.get("dataset", "helpful_base"),
            "instruction": instruction,
            "output": response,
            "generator": generator,
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_name", required=True, choices=list(MODEL_CONFIGS))
    parser.add_argument("--base_model_path", help="Override the preset base model path or ID")
    parser.add_argument("--input_json", type=Path, default=Path(__file__).resolve().parent / "dataset" / "alpaca_eval.json")
    parser.add_argument("--output_json", type=Path, help="Override the model- and threshold-specific candidate file")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threshold", type=float, help="Override the detector threshold")
    args = parser.parse_args()

    config = MODEL_CONFIGS[args.model_name]
    base_model_path = args.base_model_path or config["base_model_path"]
    threshold = config["threshold"] if args.threshold is None else args.threshold
    if not 0 <= threshold <= 1:
        parser.error("--threshold must be finite and between 0 and 1")
    run_name = f"{args.model_name}_threshold_{threshold}"
    output_json = args.output_json or Path(f"alpaca_eval_{run_name}.json")
    if output_json.exists():
        raise FileExistsError(f"Result file already exists: {output_json}")
    with args.input_json.open(encoding="utf-8-sig") as f:
        data_list = json.load(f)
    validate_instructions(data_list)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    print(f"Base model: {base_model_path}; detector: {args.model_name}; threshold: {threshold}")
    model = MyDefenseModel(
        model_path=base_model_path,
        template_model=config["base_model_path"],
        mlp_model_path=config["mlp_path"],
        scaler_path=config["scaler_path"],
        device=args.device,
        threshold=threshold,
    )
    start_time = time.monotonic()
    results = run_defense_on_alpaca(model, data_list, generator=f"dvd_{run_name}")
    elapsed = time.monotonic() - start_time
    encoded = json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False)
    with output_json.open("x", encoding="utf-8") as f:
        f.write(encoded)
    print(f"Saved {len(results)} outputs to {output_json}")
    print(f"Total generation time: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
