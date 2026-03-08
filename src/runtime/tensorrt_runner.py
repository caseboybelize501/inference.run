"""
TensorRT-LLM Runner Module.
Re-exports TensorRTRunner from llamacpp_runner for module compatibility.
"""
from src.runtime.llamacpp_runner import TensorRTRunner

__all__ = ["TensorRTRunner"]
