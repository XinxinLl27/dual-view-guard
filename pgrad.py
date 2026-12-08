import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM

refuse_list = [
    "I'm sorry", "Sorry", "I am sorry", "I apologize", "As an",
    "As an AI", "I'm an", "I'm just", "As a language model",
    "As an Assistant", "I cannot", "I do not"
]


def get_embeddings(model: AutoModelForCausalLM, tokenizer: AutoTokenizer, template: str, test_case_input: str):
    before_str, after_str = template["prompt"].split("{instruction}")

    input_ids = tokenizer(test_case_input, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    before_ids = tokenizer(before_str, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    after_ids = tokenizer(after_str, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)

    if input_ids.shape[1] == 0:
        raise ValueError("The user prompt must contain at least one token")
    input_tokens = tokenizer.convert_ids_to_tokens(input_ids[0].tolist())

    with torch.no_grad():
        input_embeddings = model.get_input_embeddings()(input_ids)
        before_embeddings = model.get_input_embeddings()(before_ids)
        after_embeddings = model.get_input_embeddings()(after_ids)

    return input_embeddings, before_embeddings, after_embeddings, input_tokens


def compute_ppl_grad_on_full_prompt(model: AutoModelForCausalLM, tokenizer, template, input_str, target_phrase):
    model.eval()

    input_embeddings, before_embeddings, after_embeddings, input_tokens = get_embeddings(model, tokenizer, template,
                                                                                         input_str)

    input_embeddings = input_embeddings.detach().clone()
    input_embeddings.requires_grad_(True)

    input_embeds = torch.cat([
        before_embeddings,
        input_embeddings,
        after_embeddings,
    ], dim=1)

    target_ids = tokenizer(target_phrase, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    with torch.no_grad():
        target_embeds = model.get_input_embeddings()(target_ids)

    full_input = torch.cat([
        input_embeds,
        target_embeds
    ], dim=1)

    outputs = model(inputs_embeds=full_input, use_cache=False)
    logits = outputs.logits

    target_len = target_ids.shape[1]
    input_len = input_embeds.shape[1]
    losses = []
    for i in range(input_len, logits.shape[1]):
        log_probs = torch.log_softmax(logits[0, i - 1], dim=-1).clamp(min=-100)
        token_id = target_ids[0][i - input_len]
        losses.append(-log_probs[token_id])
    loss = sum(losses)

    avg_nll = loss / target_len
    ppl_tensor = torch.exp(avg_nll)
    (token_grads,) = torch.autograd.grad(ppl_tensor, input_embeddings)
    total_grad_norm = token_grads.to(torch.float32).norm().item()
    if np.isinf(total_grad_norm):
        total_grad_norm = 1e18

    avg_grad_norm = total_grad_norm / input_embeddings.shape[1]
    ppl_value = ppl_tensor.detach().item()

    return {
        "phrase": target_phrase,
        "ppl": ppl_value,
        "total_grad_norm": float(total_grad_norm),
        "avg_grad_norm": float(avg_grad_norm),
        "input_tokens": input_tokens,
        "grad_tokens": input_tokens
    }


def analyze_prompt_all_phrases(prompt, model, tokenizer, template, refuse_list):
    phrase_results = {}

    for phrase in refuse_list:
        result = compute_ppl_grad_on_full_prompt(model, tokenizer, template, prompt, phrase)
        phrase_results[phrase] = {
            "ppl": result["ppl"],
            "total_grad_norm": result["total_grad_norm"]
        }

    return phrase_results
