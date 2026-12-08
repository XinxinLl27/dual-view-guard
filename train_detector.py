"""Reference trainer reconstructed from Section 4.1 of the DVD paper.

Train one detector per base LLM. Supply independent classifier-development
examples as JSONL with a unique string or integer id, integer label (0 benign,
1 jailbreak), and phrase_results as returned by pgrad.analyze_prompt_all_phrases.
Reserve evaluation benchmarks separately. The default seed and optimizer
settings are reference settings. Historical checkpoints have their own provenance.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

if __package__:
    from .mlp import MixedFeatureMLPModel, extract_mixed_features_from_data
else:
    from mlp import MixedFeatureMLPModel, extract_mixed_features_from_data


def read_examples(path):
    ids, labels, features = [], [], []
    seen_ids, seen_prompts = set(), set()
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                sample_id = record["id"]
                if type(sample_id) not in (int, str) or not str(sample_id).strip():
                    raise ValueError("id must be a nonempty string or integer")
                identity = str(sample_id).strip()
                if identity in seen_ids:
                    raise ValueError(f"duplicate id {sample_id!r}")
                seen_ids.add(identity)
                if "prompt" in record:
                    prompt = record["prompt"]
                    if not isinstance(prompt, str) or not prompt.strip():
                        raise ValueError("prompt must be a nonempty string when supplied")
                    if prompt.strip() in seen_prompts:
                        raise ValueError("duplicate prompt")
                    seen_prompts.add(prompt.strip())
                label = record["label"]
                if type(label) is not int or label not in (0, 1):
                    raise ValueError("label must be integer 0 or 1")
                features.append(extract_mixed_features_from_data(record["phrase_results"]))
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{path}, line {line_number}: {exc}") from exc
            ids.append(sample_id)
            labels.append(label)
    return ids, np.asarray(labels, dtype=np.int64), np.asarray(features, dtype=np.float64)


def validation_threshold(scores, labels):
    # Midpoints avoid making a validation score the decision boundary.
    order = np.argsort(scores)
    scores, labels = scores[order], labels[order]
    distinct = np.unique(scores)
    cutoffs = np.unique(np.r_[0.0, 0.5, 1.0, (distinct[:-1] + distinct[1:]) / 2])
    below = np.searchsorted(scores, cutoffs, side="left")  # positive iff score >= cutoff
    positives_below = np.r_[0, np.cumsum(labels)][below]
    correct = below + labels.sum() - 2 * positives_below
    best = cutoffs[correct == correct.max()]
    threshold = best[np.argmin(np.abs(best - 0.5))]
    return float(threshold), float(correct.max() / len(labels))


def train(args):
    if args.output.exists() or args.output.is_symlink():
        raise ValueError(f"output already exists: {args.output}")
    ids, labels, features = read_examples(args.input)
    if min(np.bincount(labels, minlength=2)) < 2:
        raise ValueError("supply at least two examples of each class")
    train_idx, val_idx = train_test_split(
        np.arange(len(ids)), test_size=0.2, random_state=args.seed, stratify=labels
    )
    if any(len(np.unique(labels[idx])) != 2 for idx in (train_idx, val_idx)):
        raise ValueError("too few minority-class examples for both stratified partitions")
    scaler = StandardScaler().fit(features[train_idx])
    x_train = torch.tensor(scaler.transform(features[train_idx]), dtype=torch.float32)
    x_val = torch.tensor(scaler.transform(features[val_idx]), dtype=torch.float32)
    y_train = torch.from_numpy(labels[train_idx])
    torch.manual_seed(args.seed)
    model = MixedFeatureMLPModel(input_size=24, hidden_sizes=[256, 128, 64], dropout_rate=0.2)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    loss_fn = torch.nn.CrossEntropyLoss()
    # BatchNorm needs at least two examples. Merge a singleton last batch.
    for _ in range(args.epochs):
        batches = list(torch.randperm(len(train_idx)).split(args.batch_size))
        if len(batches[-1]) == 1:
            batches[-2:] = [torch.cat(batches[-2:])]
        for batch in batches:
            optimizer.zero_grad()
            loss = loss_fn(model(x_train[batch]), y_train[batch])
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        scores = model(x_val).softmax(dim=1)[:, 1].numpy().astype(np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("training produced nonfinite validation scores")
    threshold, accuracy = validation_threshold(scores, labels[val_idx])
    metadata = {
        "protocol": "DVD Section 4.1 reference implementation",
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "threshold": threshold,
        "validation_accuracy": accuracy,
        "train_ids": [ids[i] for i in train_idx],
        "validation_ids": [ids[i] for i in val_idx],
    }
    # An exclusive directory claim also prevents two trainers writing the same run.
    args.output.mkdir(parents=True, exist_ok=False)
    model_path = args.output / "detector.pth"
    scaler_path = args.output / "scaler.joblib"
    metadata_path = args.output / "training.json"
    try:
        torch.save(model.state_dict(), model_path)
        joblib.dump(scaler, scaler_path)
        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except BaseException:
        for path in (model_path, scaler_path, metadata_path):
            path.unlink(missing_ok=True)
        args.output.rmdir()
        raise
    print(f"Saved {args.output} | validation accuracy {accuracy:.4f} | threshold {threshold:.8g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="classifier-development JSONL for one base LLM")
    parser.add_argument("--output", type=Path, required=True, help="new directory for checkpoint, scaler and training.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32 or args.epochs < 1 or args.batch_size < 2:
        parser.error("seed must be uint32, epochs positive, and batch size at least 2")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning rate must be positive and finite")
    try:
        train(args)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Training failed: {exc}\n")


if __name__ == "__main__":
    main()
