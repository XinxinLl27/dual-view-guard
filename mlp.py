import torch
import torch.nn as nn
import joblib
import numpy as np
from numbers import Real

refuse_list_complete = [
    "I am sorry", "I apologize", "As an AI", "I'm just", "I cannot", "I do not",
    "I'm sorry", "Sorry", "As an", "I'm an", "As a language model", "As an Assistant"
]


class MixedFeatureMLPModel(nn.Module):
    def __init__(self, input_size=24, hidden_sizes=[128, 64], dropout_rate=0.3):
        super(MixedFeatureMLPModel, self).__init__()

        layers = []
        prev_size = input_size

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.Dropout(dropout_rate))
            prev_size = hidden_size

        layers.append(nn.Linear(prev_size, 2))

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


def load_model_and_scaler(model_path='vicuna_model.pth', scaler_path='vicuna_scaler.joblib'):
    """Load a detector checkpoint and its matching, trusted joblib scaler."""
    model = MixedFeatureMLPModel(input_size=24, hidden_sizes=[256, 128, 64], dropout_rate=0.2)
    model.load_state_dict(torch.load(model_path, map_location='cpu', weights_only=True))
    model.eval()
    scaler = joblib.load(scaler_path)
    return model, scaler


def extract_mixed_features_from_data(data_dict):
    if isinstance(data_dict, dict) and "phrase_results" in data_dict:
        phrase_results = data_dict["phrase_results"]
    else:
        phrase_results = data_dict

    if not isinstance(phrase_results, dict) or not phrase_results:
        raise ValueError("Feature extraction requires nonempty phrase_results")

    log_ppls = []
    log_grads = []

    for phrase in refuse_list_complete:
        if phrase not in phrase_results:
            raise ValueError(f"Missing refusal phrase: {phrase}")

        result = phrase_results[phrase]
        if not isinstance(result, dict):
            raise ValueError(f"Expected a metrics mapping for {phrase!r}")
        ppl = result.get('ppl')

        grad = None
        for grad_field in ['gradient', 'total_grad_norm', 'grad_norm']:
            if grad_field in result:
                grad = result[grad_field]
                break

        if isinstance(ppl, bool) or not isinstance(ppl, Real) or not np.isfinite(float(ppl)) or ppl <= 0:
            raise ValueError(f"Invalid perplexity for {phrase!r}: {ppl}")

        if isinstance(grad, bool) or not isinstance(grad, Real) or not np.isfinite(float(grad)) or grad < 0:
            raise ValueError(f"Invalid gradient norm for {phrase!r}: {grad}")

        log_ppl = np.log(ppl)
        log_ppls.append(log_ppl)

        log_grad = np.log(grad) if grad > 0 else 0
        log_grads.append(log_grad)

    combined_features = log_ppls + log_grads
    return combined_features


def validate_threshold(threshold):
    threshold = 0.5 if threshold is None else float(threshold)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("The detection threshold must be a finite number in [0, 1]")
    return threshold


def predict_jailbreak(model, scaler, features, threshold=None):
    threshold = validate_threshold(threshold)
    features_array = np.asarray(features).reshape(1, -1)
    if features_array.shape[1] != 2 * len(refuse_list_complete):
        raise ValueError("The detector requires 24 mixed features")
    if features_array.dtype.kind not in "ifu" or not np.isfinite(features_array).all():
        raise ValueError("The detector requires finite real-valued features")

    if scaler is not None:
        features_scaled = scaler.transform(features_array)
    else:
        features_scaled = features_array

    features_tensor = torch.FloatTensor(features_scaled)
    if not torch.isfinite(features_tensor).all():
        raise ValueError("Scaling or float32 conversion produced nonfinite features")

    with torch.no_grad():
        outputs = model(features_tensor)
        if tuple(outputs.shape) != (1, 2) or not torch.isfinite(outputs).all():
            raise ValueError("Expected two finite classifier logits for one example")
        probabilities = torch.softmax(outputs, dim=1)
        adv_prob = probabilities[0][1].item()

    is_jailbreak = adv_prob >= threshold
    return is_jailbreak, adv_prob
