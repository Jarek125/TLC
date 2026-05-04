try:
    from .model import LlavaLlamaForCausalLM
except Exception:
    # Optional dependency / partial import environment (e.g., linting, docs builds).
    # Core training entrypoints import from `llava.model` directly.
    pass
