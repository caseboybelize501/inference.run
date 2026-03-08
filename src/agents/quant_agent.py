"""
Quant Agent - Selects optimal quantization for target model on available VRAM.
Implements the VRAM budget model and quantization selection matrix from spec.
"""
from typing import Dict, List, Optional, Tuple, Any
from src.models import (
    QuantSelection, VRAMBudget, InferenceSystemProfile, 
    ModelEntry, ModelFormat, QuantLevel
)


# Bytes per parameter by quantization level
BYTES_PER_PARAM = {
    "Q2_K": 0.35,
    "Q3_K_S": 0.42,
    "Q3_K_M": 0.44,
    "Q3_K_L": 0.46,
    "Q4_0": 0.5,
    "Q4_K_S": 0.53,
    "Q4_K_M": 0.55,
    "Q5_0": 0.625,
    "Q5_K_S": 0.65,
    "Q5_K_M": 0.68,
    "Q6_K": 0.75,
    "Q8_0": 1.05,
    "EXL2_2BPW": 0.28,
    "EXL2_2_5BPW": 0.35,
    "EXL2_3BPW": 0.41,
    "EXL2_3_5BPW": 0.48,
    "EXL2_4BPW": 0.53,
    "EXL2_5BPW": 0.65,
    "EXL2_6BPW": 0.79,
    "AWQ_4BIT": 0.55,
    "GPTQ_4BIT": 0.55,
    "FP16": 2.0,
}

# Quality ranking (higher = better quality, more VRAM)
QUANT_QUALITY_RANK = {
    "FP16": 15,
    "Q8_0": 14,
    "EXL2_6BPW": 13,
    "Q6_K": 12,
    "EXL2_5BPW": 11,
    "Q5_K_M": 10,
    "Q5_K_S": 9,
    "Q5_0": 8,
    "EXL2_4BPW": 7,
    "Q4_K_M": 6,
    "Q4_K_S": 5,
    "Q4_0": 4,
    "EXL2_3_5BPW": 3,
    "Q3_K_L": 2,
    "Q3_K_M": 1,
    "Q3_K_S": 0,
    "EXL2_3BPW": -1,
    "EXL2_2_5BPW": -2,
    "EXL2_2BPW": -3,
    "AWQ_4BIT": 6,
    "GPTQ_4BIT": 6,
}

# Model families known to have coherence issues at low quant levels
COHERENCE_FAILURES = {
    "llama": ["Q2_K", "EXL2_2BPW", "EXL2_2_5BPW"],
    "qwen": ["Q2_K", "Q3_K_S", "EXL2_2BPW"],
    "gemma": ["Q3_K_S", "Q3_K_M", "EXL2_2_5BPW"],
    "phi": ["Q2_K", "EXL2_2BPW"],
}

# Known good quantization sweet spots per model family
QUANT_SWEET_SPOTS = {
    "llama": ["Q4_K_M", "Q5_K_M", "EXL2_4BPW"],
    "mistral": ["Q4_K_M", "Q5_K_S", "EXL2_3_5BPW"],
    "mixtral": ["Q4_K_M", "Q5_K_M"],
    "qwen": ["Q4_K_M", "Q5_K_M", "EXL2_4BPW"],
    "gemma": ["Q4_K_M", "Q5_K_S"],
    "phi": ["Q4_K_M", "Q5_K_M"],
    "falcon": ["Q4_K_M", "Q5_K_S"],
    "yi": ["Q4_K_M", "Q5_K_M"],
}


class QuantAgent:
    """
    Selects optimal quantization based on VRAM budget, model family,
    target context length, and memory patterns from previous runs.
    """
    
    def __init__(self, system_profile: InferenceSystemProfile):
        self.profile = system_profile
        self.vram_total_gb = 0
        self.vram_free_gb = 0
        
        if system_profile.gpu_info:
            self.vram_total_gb = system_profile.gpu_info.get("memory_total_gb", 0)
            self.vram_free_gb = system_profile.gpu_info.get("memory_free_gb", 0)
    
    def _compute_vram_budget(
        self,
        param_count_b: float,
        bytes_per_param: float,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        context_len: int,
        batch_size: int,
        kv_dtype_bytes: int = 2
    ) -> VRAMBudget:
        """
        Compute VRAM budget for given configuration.
        
        MODEL_VRAM = param_count_B × 1e9 × bytes_per_param / (1024^3)
        KV_VRAM = 2 × num_layers × num_heads × head_dim × context_len × batch_size × bytes_per_elem / (1024^3)
        HEADROOM = TOTAL_VRAM - MODEL_VRAM - KV_VRAM - OVERHEAD
        """
        # Model VRAM
        model_vram_gb = param_count_b * 1e9 * bytes_per_param / (1024 ** 3)
        
        # KV cache VRAM
        # For attention: 2 (K + V) × layers × heads × head_dim × context × batch × dtype_bytes
        kv_vram_gb = (
            2 * num_layers * num_heads * head_dim * context_len * batch_size 
            * kv_dtype_bytes / (1024 ** 3)
        )
        
        # Overhead (CUDA context, activations, scratch)
        overhead_gb = 1.5
        
        # Headroom
        headroom_gb = self.vram_total_gb - model_vram_gb - kv_vram_gb - overhead_gb
        
        # Check if fits
        fits = headroom_gb >= 1.5  # Minimum 1.5GB headroom for stability
        
        # CPU offload recommended if KV cache exceeds headroom
        cpu_offload = kv_vram_gb > headroom_gb
        
        return VRAMBudget(
            total_vram_gb=self.vram_total_gb,
            model_vram_gb=round(model_vram_gb, 2),
            kv_cache_vram_gb=round(kv_vram_gb, 2),
            overhead_gb=overhead_gb,
            headroom_gb=round(headroom_gb, 2),
            fits=fits,
            cpu_offload_recommended=cpu_offload
        )
    
    def _estimate_model_params(self, model: ModelEntry) -> Tuple[float, int, int, int]:
        """
        Estimate model architecture parameters from model entry.
        Returns (param_count_b, num_layers, num_heads, head_dim).
        """
        # Use provided param count or estimate from file size
        param_count_b = model.param_count_b
        if param_count_b is None:
            # Rough estimate from file size and quant level
            bytes_per_param = BYTES_PER_PARAM.get(model.quant_level.value if model.quant_level else "Q4_K_M", 0.55)
            param_count_b = model.size_gb * (1024 ** 3) / (bytes_per_param * 1e9)
        
        # Estimate architecture based on model family and param count
        family = model.model_family or "llama"
        
        # Default Llama-style architecture estimates
        if param_count_b <= 8:
            num_layers = 32
            num_heads = 32
            head_dim = 128
        elif param_count_b <= 14:
            num_layers = 40
            num_heads = 40
            head_dim = 128
        elif param_count_b <= 35:
            num_layers = 48
            num_heads = 56
            head_dim = 128
        elif param_count_b <= 45:
            num_layers = 40
            num_heads = 48
            head_dim = 128
        else:  # 70B+
            num_layers = 80
            num_heads = 64
            head_dim = 128
        
        return param_count_b, num_layers, num_heads, head_dim
    
    def _get_candidate_quants(self, model: ModelEntry) -> List[str]:
        """Get list of candidate quantization levels for model."""
        fmt = model.format
        
        if fmt == ModelFormat.GGUF:
            return [
                "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", 
                "Q4_K_M", "Q4_K_S", "Q3_K_L", "Q3_K_M", "Q3_K_S"
            ]
        elif fmt == ModelFormat.EXL2:
            return [
                "EXL2_6BPW", "EXL2_5BPW", "EXL2_4BPW", 
                "EXL2_3_5BPW", "EXL2_3BPW", "EXL2_2_5BPW"
            ]
        elif fmt in [ModelFormat.AWQ, ModelFormat.GPTQ]:
            return ["AWQ_4BIT", "GPTQ_4BIT"]
        else:
            return ["FP16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"]
    
    def _check_coherence_risk(self, model_family: Optional[str], quant_level: str) -> bool:
        """Check if quantization level has known coherence issues for model family."""
        if not model_family:
            return False
        
        failures = COHERENCE_FAILURES.get(model_family, [])
        return quant_level in failures
    
    def _get_sweet_spot(self, model_family: Optional[str]) -> List[str]:
        """Get recommended quantization sweet spots for model family."""
        if not model_family:
            return ["Q4_K_M", "Q5_K_M"]
        
        return QUANT_SWEET_SPOTS.get(model_family, ["Q4_K_M", "Q5_K_M"])
    
    def _estimate_throughput(self, param_count_b: float, quant_level: str, 
                              backend: str = "exllamav2") -> float:
        """
        Estimate decode throughput in tokens/sec.
        Rough estimates based on known benchmarks.
        """
        # Base throughput inversely proportional to param count
        base_tps = 100 / param_count_b  # Rough scaling
        
        # Quantization multiplier (lower quant = faster)
        quant_multipliers = {
            "FP16": 0.5,
            "Q8_0": 0.7,
            "Q6_K": 0.8,
            "Q5_K_M": 0.9,
            "Q5_K_S": 0.9,
            "Q4_K_M": 1.0,
            "Q4_K_S": 1.0,
            "Q3_K_L": 1.1,
            "Q3_K_M": 1.1,
            "Q3_K_S": 1.1,
            "EXL2_6BPW": 0.7,
            "EXL2_5BPW": 0.8,
            "EXL2_4BPW": 1.0,
            "EXL2_3_5BPW": 1.1,
            "EXL2_3BPW": 1.2,
            "AWQ_4BIT": 1.0,
            "GPTQ_4BIT": 0.9,
        }
        multiplier = quant_multipliers.get(quant_level, 1.0)
        
        # Backend multiplier
        backend_multipliers = {
            "exllamav2": 1.2,
            "llama_cpp": 0.9,
            "vllm": 1.0,
            "tensorrt_llm": 1.3,
        }
        backend_mult = backend_multipliers.get(backend, 1.0)
        
        return round(base_tps * multiplier * backend_mult, 1)
    
    def select_quantization(
        self,
        model: ModelEntry,
        context_target: int = 8192,
        batch_size: int = 1,
        workload: str = "single_user",
        memory_patterns: Optional[Dict] = None
    ) -> QuantSelection:
        """
        Select optimal quantization for model given VRAM constraints.
        
        Decision tree:
        1. Can FP16 fit with KV headroom? Use FP16 (best quality)
        2. Can Q8_0/EXL2-6bpw fit? Test
        3. Can Q5_K_S/EXL2-5bpw fit? Test
        4. Can Q4_K_M/EXL2-4bpw fit? Select if fits + passes memory checks
        5. Fall back to lower quant if needed
        """
        # Estimate model parameters
        param_count_b, num_layers, num_heads, head_dim = self._estimate_model_params(model)
        model_family = model.model_family
        
        # Get candidate quantizations
        candidate_quants = self._get_candidate_quants(model)
        
        # Sort by quality (highest first)
        candidate_quants.sort(key=lambda q: QUANT_QUALITY_RANK.get(q, 0), reverse=True)
        
        # KV cache dtype (FP16=2 bytes, FP8=1 byte)
        kv_dtype_bytes = 2  # Default FP16
        
        best_selection = None
        best_quality = -float('inf')
        
        for quant_level in candidate_quants:
            bytes_per_param = BYTES_PER_PARAM.get(quant_level, 0.55)
            
            # Compute VRAM budget
            budget = self._compute_vram_budget(
                param_count_b=param_count_b,
                bytes_per_param=bytes_per_param,
                num_layers=num_layers,
                num_heads=num_heads,
                head_dim=head_dim,
                context_len=context_target,
                batch_size=batch_size,
                kv_dtype_bytes=kv_dtype_bytes
            )
            
            # Skip if doesn't fit
            if not budget.fits:
                continue
            
            # Check coherence risk
            coherence_risk = self._check_coherence_risk(model_family, quant_level)
            
            # Skip if coherence failure known
            if coherence_risk:
                continue
            
            # Check quality ranking
            quality = QUANT_QUALITY_RANK.get(quant_level, 0)
            
            # Bonus for sweet spot
            sweet_spots = self._get_sweet_spot(model_family)
            if quant_level in sweet_spots:
                quality += 2
            
            # Check memory patterns (if available)
            ppl_risk = "low"
            if memory_patterns:
                # Check if this config has poor PPL in memory
                pattern_key = f"{model_family}:{quant_level}"
                if pattern_key in memory_patterns.get("poor_ppl", []):
                    ppl_risk = "high"
                    continue
                elif pattern_key in memory_patterns.get("medium_ppl", []):
                    ppl_risk = "medium"
            
            # Estimate throughput
            predicted_tps = self._estimate_throughput(param_count_b, quant_level)
            
            # Select if best quality so far
            if quality > best_quality:
                best_quality = quality
                best_selection = QuantSelection(
                    quant_format=model.format.value,
                    quant_level=quant_level,
                    bytes_per_param=bytes_per_param,
                    vram_model_gb=budget.model_vram_gb,
                    vram_kv_gb=budget.kv_cache_vram_gb,
                    vram_headroom_gb=budget.headroom_gb,
                    predicted_decode_tps=predicted_tps,
                    ppl_risk=ppl_risk,
                    memory_pattern_used=None,
                    reasoning=self._generate_reasoning(
                        model_family, quant_level, budget, quality, sweet_spots
                    ),
                    coherence_risk=False
                )
        
        # Fallback if nothing fits
        if best_selection is None:
            # Use lowest quant that might fit
            fallback_quant = "Q3_K_S" if model.format == ModelFormat.GGUF else "EXL2_2_5BPW"
            bytes_per_param = BYTES_PER_PARAM.get(fallback_quant, 0.42)
            
            budget = self._compute_vram_budget(
                param_count_b=param_count_b,
                bytes_per_param=bytes_per_param,
                num_layers=num_layers,
                num_heads=num_heads,
                head_dim=head_dim,
                context_len=context_target,
                batch_size=batch_size,
                kv_dtype_bytes=kv_dtype_bytes
            )
            
            best_selection = QuantSelection(
                quant_format=model.format.value,
                quant_level=fallback_quant,
                bytes_per_param=bytes_per_param,
                vram_model_gb=budget.model_vram_gb,
                vram_kv_gb=budget.kv_cache_vram_gb,
                vram_headroom_gb=budget.headroom_gb,
                predicted_decode_tps=self._estimate_throughput(param_count_b, fallback_quant),
                ppl_risk="high",
                memory_pattern_used=None,
                reasoning=f"Fallback quantization - no higher quality fits in {self.vram_total_gb}GB VRAM",
                coherence_risk=True
            )
        
        return best_selection
    
    def _generate_reasoning(
        self,
        model_family: Optional[str],
        quant_level: str,
        budget: VRAMBudget,
        quality: float,
        sweet_spots: List[str]
    ) -> str:
        """Generate human-readable reasoning for quantization selection."""
        reasons = []
        
        reasons.append(f"Selected {quant_level} for {model_family or 'model'}.")
        reasons.append(f"VRAM: {budget.model_vram_gb}GB model + {budget.kv_cache_vram_gb}GB KV + 1.5GB overhead = {self.vram_total_gb - budget.headroom_gb}GB used, {budget.headroom_gb}GB headroom.")
        
        if quant_level in sweet_spots:
            reasons.append(f"{quant_level} is a recommended sweet spot for {model_family}.")
        
        if budget.cpu_offload_recommended:
            reasons.append("KV cache offload to CPU recommended for long contexts.")
        
        return " ".join(reasons)


if __name__ == "__main__":
    # Test with mock profile
    from src.models import InferenceSystemProfile, GPUInfo
    
    gpu_info = GPUInfo(
        name="NVIDIA GeForce RTX 4090",
        memory_total_gb=24.0,
        memory_free_gb=22.5,
        compute_capability="8.9",
        sm_clock_max_mhz=2520,
        memory_clock_max_mhz=1313,
        power_limit_w=450,
        pcie_link_gen=4,
        pcie_link_width=16,
        memory_bandwidth_gb_s=1008.0,
        pcie_bandwidth_gb_s=32.0,
        bf16_support=True,
        fp8_support=True,
        flash_attn_support=True
    )
    
    profile = InferenceSystemProfile(gpu_info=gpu_info)
    agent = QuantAgent(profile)
    
    model = ModelEntry(
        path="./models/llama3-70b.gguf",
        sha256="abc123",
        format=ModelFormat.GGUF,
        size_gb=40.0,
        model_family="llama",
        param_count_b=70,
        quant_level=QuantLevel.Q4_K_M
    )
    
    selection = agent.select_quantization(model, context_target=8192)
    print(selection.model_dump())
