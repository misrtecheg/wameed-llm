"""Legacy compatibility entrypoint re-exporting ``wameed.model.lora``."""
from wameed.model.lora import LoRA, apply_lora, load_lora, save_lora, merge_lora

__all__ = ["LoRA", "apply_lora", "load_lora", "save_lora", "merge_lora"]
