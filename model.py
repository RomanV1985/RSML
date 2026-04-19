import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class LocalLLM:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.torch_dtype = torch.float16 if self.device == "cuda" else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=self.torch_dtype,
            device_map="auto" if self.device == "cuda" else None,
        )

        if self.device != "cuda":
            self.model.to(self.device)

        self.model.eval()

    def _build_prompt(self, messages: list[dict[str, str]]) -> str:
        parts: list[str] = []
        for msg in messages:
            parts.append(f"{msg['role']}: {msg['content']}")
        parts.append("assistant:")
        return "\n".join(parts)

    def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        top_p: float,
        max_new_tokens: int,
    ) -> tuple[str, dict[str, int]]:
        prompt = self._build_prompt(messages)
        model_device = getattr(self.model, "device", None) or next(self.model.parameters()).device
        inputs = self.tokenizer(prompt, return_tensors="pt").to(model_device)
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=temperature > 0,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        input_len = inputs["input_ids"].shape[1]
        generated_ids = output_ids[0][input_len:]
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        usage = {
            "prompt_tokens": int(input_len),
            "completion_tokens": int(generated_ids.shape[0]),
            "total_tokens": int(input_len + generated_ids.shape[0]),
        }
        return text, usage


_model_cache: dict[str, LocalLLM] = {}


def get_model(model_name: str) -> LocalLLM:
    env_model_name = os.getenv("LOCAL_MODEL_NAME")
    resolved_name = env_model_name or model_name
    if resolved_name not in _model_cache:
        _model_cache[resolved_name] = LocalLLM(resolved_name)
    return _model_cache[resolved_name]
