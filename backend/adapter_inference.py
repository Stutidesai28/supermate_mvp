# adapter_inference.py
import os
import torch
from dotenv import load_dotenv

load_dotenv()

USE_OPENAI_FALLBACK = False

try:
    from peft import PeftModel
    from transformers import AutoTokenizer, AutoModelForCausalLM
    has_peft = True
except Exception:
    has_peft = False
    # We'll fallback to OpenAI via LangChain if available
    USE_OPENAI_FALLBACK = True

BASE_MODEL = os.getenv("BASE_MODEL", None)  # e.g., meta-llama/Llama-2-7b-chat-hf
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_model_with_adapter(adapter_dir: str):
    """
    Load base model + adapter via PeftModel if available.
    adapter_dir: path to adapter directory saved with peft
    Returns (tokenizer, model) or raises if not available.
    """
    if not has_peft or BASE_MODEL is None:
        raise RuntimeError("PEFT not available or BASE_MODEL not set. Use OpenAI fallback.")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, device_map="auto", torch_dtype=torch.float16)
    model = PeftModel.from_pretrained(model, adapter_dir, device_map="auto")
    model.eval()
    return tokenizer, model

def generate_response_local(tokenizer, model, prompt: str, max_new_tokens: int = 256):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True, top_p=0.92, temperature=0.2)
    return tokenizer.decode(out[0], skip_special_tokens=True)

# High-level function: tries local adapter, else raises to let caller fallback
def run_with_adapter(adapter_dir: str, prompt: str):
    try:
        tokenizer, model = load_model_with_adapter(adapter_dir)
        return generate_response_local(tokenizer, model, prompt)
    except Exception as e:
        raise RuntimeError(f"Adapter inference failed: {e}")
