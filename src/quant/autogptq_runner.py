"""
AutoGPTQ Runner Module.
Re-exports AutoGPTQQuantizer from llamacpp_quantizer for module compatibility.
"""
from src.quant.llamacpp_quantizer import AutoGPTQQuantizer

__all__ = ["AutoGPTQQuantizer"]
