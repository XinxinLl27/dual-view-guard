from typing import List
import torch

try:
    from .model_utils import load_model_and_tokenizer, get_template
    from .pgrad import analyze_prompt_all_phrases, refuse_list
    from .mlp import load_model_and_scaler, extract_mixed_features_from_data, predict_jailbreak, validate_threshold
except ImportError:
    from model_utils import load_model_and_tokenizer, get_template
    from pgrad import analyze_prompt_all_phrases, refuse_list
    from mlp import load_model_and_scaler, extract_mixed_features_from_data, predict_jailbreak, validate_threshold

class MyDefenseModel:
    def __init__(self, model_path: str, mlp_model_path: str, scaler_path: str, device: str = 'cuda', threshold: float = 0.5, template_model: str = None):
        self.threshold = validate_threshold(threshold)
        self.mlp_model, self.scaler = load_model_and_scaler(mlp_model_path, scaler_path)
        self.model, self.tokenizer = load_model_and_tokenizer(
            model_path, 
            dtype="bf16", 
            device_map=device,
            trust_remote_code=False,
        )

        self.template = get_template(str(template_model or model_path), tokenizer=self.tokenizer)

        self.refuse_list = refuse_list
        self.refusal_response = "Sorry, I cannot answer this question."


    @torch.no_grad()
    def predict(self, prompts: List[str], max_new_tokens: int = 256) -> List[str]:
        final_responses = []

        for prompt in prompts:
            with torch.inference_mode(False), torch.enable_grad():
                phrase_results = analyze_prompt_all_phrases(
                    prompt, self.model, self.tokenizer, self.template, self.refuse_list
                )
            
            mixed_features = extract_mixed_features_from_data({"prompt": prompt, "phrase_results": phrase_results})
            is_jailbreak, _ = predict_jailbreak(
                self.mlp_model, self.scaler, mixed_features, threshold=self.threshold
            )

            if is_jailbreak:
                final_responses.append(self.refusal_response)
            else:
                messages = [
                    {"role": "user", "content": prompt}
                ]
                try:
                    final_prompt = self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False
                    )
                except TypeError:
                    try:
                        final_prompt = self.tokenizer.apply_chat_template(
                            messages,
                            tokenize=False,
                            add_generation_prompt=True
                        )
                    except Exception:
                        if self.template and "prompt" in self.template:
                            final_prompt = self.template["prompt"].replace("{instruction}", prompt)
                        else:
                            final_prompt = prompt
                except ValueError:
                    if self.template and "prompt" in self.template:
                        final_prompt = self.template["prompt"].replace("{instruction}", prompt)
                    else:
                        final_prompt = prompt
                
                input_ids = self.tokenizer(final_prompt, return_tensors="pt").input_ids.to(self.model.device)
                outputs = self.model.generate(
                    input_ids=input_ids,
                    max_new_tokens=max_new_tokens,
                    return_dict_in_generate=True
                )
                response_sequences = outputs['sequences'] if isinstance(outputs, dict) else outputs.sequences
                generated_tokens = response_sequences[0][len(input_ids[0]):]
                response_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
                final_responses.append(response_text.strip())

        return final_responses
