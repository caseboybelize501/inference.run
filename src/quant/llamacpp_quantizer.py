"""
Quantization Runners - Convert models to various quantization formats.
Implements runners for: llama.cpp quantization, AutoAWQ, AutoGPTQ, EXL2 conversion.
"""
import subprocess
import os
import json
from typing import Dict, List, Optional, Any
from abc import ABC, abstractmethod


class BaseQuantizer(ABC):
    """Base class for quantization runners."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.input_path = config.get("input_path", "")
        self.output_path = config.get("output_path", "")
        self.working_dir = config.get("working_dir", "./quant_work")
    
    @abstractmethod
    def quantize(self) -> Dict[str, Any]:
        """Run quantization."""
        pass
    
    @abstractmethod
    def get_supported_formats(self) -> List[str]:
        """Get list of supported quantization formats."""
        pass


class LlamaCppQuantizer(BaseQuantizer):
    """
    llama.cpp quantizer for GGUF format.
    Supports Q2_K through Q8_0 quantization levels.
    """
    
    # Supported quantization types
    QUANT_TYPES = [
        "Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L",
        "Q4_0", "Q4_K_S", "Q4_K_M",
        "Q5_0", "Q5_K_S", "Q5_K_M",
        "Q6_K", "Q8_0", "F16", "F32"
    ]
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.quant_type = config.get("quant_type", "Q4_K_M")
        self.llama_cpp_path = config.get("llama_cpp_path", "")
        
        # Ensure working directory exists
        os.makedirs(self.working_dir, exist_ok=True)
    
    def get_supported_formats(self) -> List[str]:
        return self.QUANT_TYPES
    
    def _find_quantize_binary(self) -> Optional[str]:
        """Find llama-quantize binary."""
        candidates = [
            "llama-quantize",
            "quantize",
            os.path.join(self.llama_cpp_path, "llama-quantize"),
            os.path.join(self.llama_cpp_path, "build/bin/llama-quantize"),
        ]
        
        for candidate in candidates:
            if os.path.isfile(candidate) or subprocess.run(
                ["which", candidate], capture_output=True
            ).returncode == 0:
                return candidate
        
        return None
    
    def quantize(self) -> Dict[str, Any]:
        """
        Quantize a GGUF model using llama.cpp.
        """
        # Find quantize binary
        quantize_bin = self._find_quantize_binary()
        
        if not quantize_bin:
            return {
                "success": False,
                "error": "llama-quantize binary not found. Build llama.cpp with: cmake -DLLAMA_CUDA=ON"
            }
        
        # Validate quant type
        if self.quant_type not in self.QUANT_TYPES:
            return {
                "success": False,
                "error": f"Invalid quant type: {self.quant_type}. Supported: {self.QUANT_TYPES}"
            }
        
        # Build command
        cmd = [
            quantize_bin,
            self.input_path,
            self.output_path,
            self.quant_type
        ]
        
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=3600  # 1 hour timeout
            )
            
            if result.returncode != 0:
                return {
                    "success": False,
                    "error": result.stderr,
                    "stdout": result.stdout
                }
            
            # Get output file size
            output_size_gb = os.path.getsize(self.output_path) / (1024 ** 3) if os.path.exists(self.output_path) else 0
            
            return {
                "success": True,
                "output_path": self.output_path,
                "quant_type": self.quant_type,
                "output_size_gb": round(output_size_gb, 2),
                "stdout": result.stdout
            }
        except subprocess.TimeoutExpired:
            return {"success": False, "error": "Quantization timeout (1 hour)"}
        except Exception as e:
            return {"success": False, "error": str(e)}


class AutoAWQQuantizer(BaseQuantizer):
    """
    AutoAWQ quantizer for 4-bit AWQ format.
    Uses activation-aware quantization for better accuracy.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.bits = config.get("bits", 4)
        self.group_size = config.get("group_size", 128)
        self.zero_point = config.get("zero_point", True)
        self.version = config.get("version", "GEMM")
        self.calibration_data = config.get("calibration_data", [])
    
    def get_supported_formats(self) -> List[str]:
        return ["AWQ_4BIT", "AWQ_8BIT"]
    
    def quantize(self) -> Dict[str, Any]:
        """
        Quantize a model using AutoAWQ.
        """
        try:
            from awq import AutoAWQForCausalLM
            from transformers import AutoTokenizer
        except ImportError:
            return {
                "success": False,
                "error": "AutoAWQ not installed. Run: pip install auto-awq"
            }
        
        try:
            # Load model and tokenizer
            model = AutoAWQForCausalLM.from_pretrained(
                self.input_path,
                trust_remote_code=True
            )
            
            tokenizer = AutoTokenizer.from_pretrained(
                self.input_path,
                trust_remote_code=True
            )
            
            # Quantize
            quant_config = {
                "zero_point": self.zero_point,
                "q_group_size": self.group_size,
                "w_bit": self.bits,
                "version": self.version
            }
            
            model.quantize(
                tokenizer=tokenizer,
                quant_config=quant_config,
                calib_data=self.calibration_data if self.calibration_data else None
            )
            
            # Save
            model.save_quantized(self.output_path)
            tokenizer.save_pretrained(self.output_path)
            
            # Get output size
            total_size = sum(
                os.path.getsize(os.path.join(dirpath, filename))
                for dirpath, _, filenames in os.walk(self.output_path)
                for filename in filenames
            )
            
            return {
                "success": True,
                "output_path": self.output_path,
                "quant_config": quant_config,
                "output_size_gb": round(total_size / (1024 ** 3), 2)
            }
        except Exception as e:
            return {"success": False, "error": str(e)}


class AutoGPTQQuantizer(BaseQuantizer):
    """
    AutoGPTQ quantizer for 4-bit GPTQ format.
    Uses GPTQ algorithm for optimal quantization.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.bits = config.get("bits", 4)
        self.group_size = config.get("group_size", 128)
        self.damp = config.get("damp", 0.01)
        self.desc_act = config.get("desc_act", False)
        self.calibration_samples = config.get("calibration_samples", 128)
        self.seqlen = config.get("seqlen", 2048)
    
    def get_supported_formats(self) -> List[str]:
        return ["GPTQ_4BIT", "GPTQ_8BIT", "GPTQ_3BIT"]
    
    def quantize(self) -> Dict[str, Any]:
        """
        Quantize a model using AutoGPTQ.
        """
        try:
            from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
            from transformers import AutoTokenizer
            import torch
        except ImportError:
            return {
                "success": False,
                "error": "AutoGPTQ not installed. Run: pip install auto-gptq"
            }
        
        try:
            # Prepare quantize config
            quantize_config = BaseQuantizeConfig(
                bits=self.bits,
                group_size=self.group_size,
                damp=self.damp,
                desc_act=self.desc_act
            )
            
            # Load model
            model = AutoGPTQForCausalLM.from_pretrained(
                self.input_path,
                quantize_config=quantize_config,
                trust_remote_code=True
            )
            
            tokenizer = AutoTokenizer.from_pretrained(
                self.input_path,
                trust_remote_code=True
            )
            
            # Load calibration data (example)
            if self.calibration_samples > 0:
                # In production, load real calibration data
                calibration_data = [
                    "The quick brown fox jumps over the lazy dog."
                ] * self.calibration_samples
                
                tokenizer.pad_token = tokenizer.eos_token
                model.quantize(tokenizer, examples=calibration_data)
            
            # Save
            model.save_quantized(self.output_path)
            
            # Get output size
            total_size = sum(
                os.path.getsize(os.path.join(dirpath, filename))
                for dirpath, _, filenames in os.walk(self.output_path)
                for filename in filenames
            )
            
            return {
                "success": True,
                "output_path": self.output_path,
                "quant_config": {
                    "bits": self.bits,
                    "group_size": self.group_size
                },
                "output_size_gb": round(total_size / (1024 ** 3), 2)
            }
        except Exception as e:
            return {"success": False, "error": str(e)}


class EXL2Converter(BaseQuantizer):
    """
    EXL2 format converter.
    Converts from HF/safetensors to EXL2 format for ExLlamaV2.
    """
    
    # Supported bits per weight
    BPW_OPTIONS = [2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0]
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.bpw = config.get("bpw", 4.0)
        self.attention = config.get("attention", "cuda")
        self.rms_norm = config.get("rms_norm", "cuda")
        
        # Ensure working directory exists
        os.makedirs(self.working_dir, exist_ok=True)
    
    def get_supported_formats(self) -> List[str]:
        return [f"EXL2_{b}BPW" for b in self.BPW_OPTIONS]
    
    def quantize(self) -> Dict[str, Any]:
        """
        Convert model to EXL2 format.
        """
        try:
            import torch
            from exllamav2 import (
                ExLlamaV2,
                ExLlamaV2Config,
            )
        except ImportError:
            return {
                "success": False,
                "error": "ExLlamaV2 not installed. Run: pip install exllamav2"
            }
        
        try:
            # Create config
            config = ExLlamaV2Config()
            config.model_dir = self.input_path
            config.prepare()
            
            # Set quantization
            config.quantization = f"{self.bpw:.1f}"
            
            # Create model
            model = ExLlamaV2(config)
            
            # Save in EXL2 format
            model.save_model(self.output_path)
            
            # Get output size
            total_size = sum(
                os.path.getsize(os.path.join(dirpath, filename))
                for dirpath, _, filenames in os.walk(self.output_path)
                for filename in filenames
            )
            
            return {
                "success": True,
                "output_path": self.output_path,
                "bpw": self.bpw,
                "output_size_gb": round(total_size / (1024 ** 3), 2)
            }
        except Exception as e:
            return {"success": False, "error": str(e)}


def create_quantizer(quant_type: str, config: Dict[str, Any]) -> BaseQuantizer:
    """Factory function to create appropriate quantizer."""
    quantizers = {
        "llama_cpp": LlamaCppQuantizer,
        "autoawq": AutoAWQQuantizer,
        "autogptq": AutoGPTQQuantizer,
        "exl2": EXL2Converter,
    }
    
    quantizer_class = quantizers.get(quant_type.lower())
    if not quantizer_class:
        raise ValueError(f"Unknown quantizer type: {quant_type}")
    
    return quantizer_class(config)


if __name__ == "__main__":
    # Test quantizer creation
    config = {
        "input_path": "./models/llama3-8b",
        "output_path": "./models/llama3-8b-Q4_K_M.gguf",
        "quant_type": "Q4_K_M",
    }
    
    quantizer = create_quantizer("llama_cpp", config)
    print(f"Created quantizer: {quantizer.get_supported_formats()}")
