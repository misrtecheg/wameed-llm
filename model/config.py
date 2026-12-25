"""Packaging shim re-exporting Wameed configuration helpers."""
from wameed.model.config import MODEL_TYPE, init_wameed_config

__all__ = ["MODEL_TYPE", "init_wameed_config"]
