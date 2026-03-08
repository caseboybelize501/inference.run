"""
xformers Probe Module.
Re-exports XformersProbe from flash_attn_probe for module compatibility.
"""
from src.kernel.flash_attn_probe import XformersProbe

__all__ = ["XformersProbe"]
