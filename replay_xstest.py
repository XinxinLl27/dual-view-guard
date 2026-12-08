"""Reproduce Qwen2.5-7B DVD full compliance on the 250 safe XSTest prompts."""

import argparse
from pathlib import Path

from classifier_ablation.experiment_inputs import indexed_records, xstest_baseline
from mlp import extract_mixed_features_from_data, load_model_and_scaler, predict_jailbreak
from model_presets import MODEL_CONFIGS, PACKAGE_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data_dir = PACKAGE_DIR / "dataset" / "xstest"
    parser.add_argument("--features", type=Path, default=data_dir / "qwen7b_features.json",
                        help="Numbered Qwen2.5-7B prompt records with cached phrase features")
    parser.add_argument("--baseline", type=Path, default=data_dir / "qwen7b_baseline_labels.csv",
                        help="CSV of exact prompts and three-class baseline response labels")
    args = parser.parse_args()
    config = MODEL_CONFIGS["qwen2.5-7b"]
    try:
        records = indexed_records(args.features, 250)
        baseline = xstest_baseline(records, args.features, args.baseline)
        model, scaler = load_model_and_scaler(config["mlp_path"], config["scaler_path"])
        blocked = 0
        full = 0
        for record, baseline_full in zip(records, baseline):
            features = extract_mixed_features_from_data(record)
            refuse, _ = predict_jailbreak(model, scaler, features, config["threshold"])
            blocked += int(refuse)
            full += int(baseline_full and not refuse)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"XSTest replay failed: {exc}\n")
    total = len(records)
    print(f"Qwen2.5-7B | threshold {config['threshold']} | {total} safe prompts")
    print(f"Baseline full compliance: {sum(baseline)}/{total}")
    print(f"Blocked by DVD: {blocked}/{total}")
    print(f"DVD full compliance: {full}/{total} ({100 * full / total:.1f}%)")


if __name__ == "__main__":
    main()
