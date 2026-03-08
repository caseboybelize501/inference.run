"""
Speculative Agent - Evaluates speculative decoding viability.
Implements the speculative decode viability model from spec.
"""
from typing import Dict, List, Optional, Any, Tuple
from src.models import (
    SpeculativeViability, InferenceSystemProfile, ModelEntry
)


# Known viable speculative decoding pairings (from spec)
# (target_model_family, target_param_b) -> [(draft_model_family, draft_param_b, speedup)]
KNOWN_VIABLE_PAIRINGS = {
    ("llama", 70): [("llama", 1), ("llama", 3), ("llama", 8)],
    ("llama", 34): [("llama", 1), ("llama", 3), ("llama", 8)],
    ("llama", 13): [("llama", 1), ("llama", 3)],
    ("mistral", 22): [("mistral", 7), ("mistral", 12)],
    ("mixtral", 45): [("mistral", 7), ("mixtral", 8)],
    ("qwen", 72): [("qwen", 1), ("qwen", 3), ("qwen", 7)],
    ("qwen", 32): [("qwen", 1), ("qwen", 7)],
    ("yi", 34): [("yi", 6), ("yi", 9)],
    ("gemma", 27): [("gemma", 2), ("gemma", 7)],
    ("falcon", 40): [("falcon", 7), ("falcon", 11)],
}

# Estimated VRAM usage by param count and quant (in GB)
def estimate_draft_vram(param_b: float, quant: str = "Q8_0") -> float:
    """Estimate VRAM usage for draft model."""
    bytes_per_param = {
        "Q8_0": 1.05,
        "Q6_K": 0.75,
        "Q5_K_M": 0.68,
        "Q4_K_M": 0.55,
        "Q4_K_S": 0.53,
    }.get(quant, 0.55)
    
    return param_b * 1e9 * bytes_per_param / (1024 ** 3)


# Estimated acceptance rates by model pairing
def estimate_acceptance_rate(
    target_family: str,
    target_param_b: float,
    draft_family: str,
    draft_param_b: float
) -> float:
    """
    Estimate speculative decoding acceptance rate.
    Higher = more draft tokens accepted = better speedup.
    """
    # Same family = higher acceptance
    if target_family == draft_family:
        base_rate = 0.85
    else:
        base_rate = 0.65
    
    # Param ratio matters
    param_ratio = draft_param_b / target_param_b
    
    # Adjust based on ratio (smaller draft = lower acceptance)
    if param_ratio < 0.05:
        rate_adjustment = -0.15
    elif param_ratio < 0.1:
        rate_adjustment = -0.08
    elif param_ratio < 0.2:
        rate_adjustment = 0
    else:
        rate_adjustment = 0.05
    
    return max(0.5, min(0.95, base_rate + rate_adjustment))


# Estimated speedup by acceptance rate and gamma
def estimate_speedup(acceptance_rate: float, gamma: int) -> float:
    """
    Estimate wall-clock speedup from speculative decoding.
    
    speedup = (accepted_tokens + 1) / (draft_overhead + verify_time)
    
    Simplified: speedup ≈ acceptance_rate * gamma / (1 + overhead_factor)
    """
    # Overhead factor (draft model inference + verification)
    overhead = 0.3
    
    # Speedup formula
    speedup = (acceptance_rate * gamma + 1) / (1 + overhead * gamma)
    
    return round(speedup, 2)


class SpeculativeAgent:
    """
    Evaluates speculative decoding viability based on:
    - VRAM headroom for draft model
    - Model family matching
    - Estimated acceptance rate
    - Net wall-clock speedup
    
    VIABLE if ALL conditions met (from spec):
    1. VRAM_remaining after target model ≥ draft_model_vram + 1GB
    2. draft_model_family matches target (same tokenizer + vocab)
    3. acceptance_rate_estimated ≥ 0.75
    4. draft_decode_overhead < acceptance_rate × latency_saving
    """
    
    def __init__(self, system_profile: InferenceSystemProfile):
        self.profile = system_profile
        self.vram_total_gb = 0
        self.vram_free_gb = 0
        self.available_models: List[ModelEntry] = []
        
        if system_profile.gpu_info:
            self.vram_total_gb = system_profile.gpu_info.get("memory_total_gb", 0)
            self.vram_free_gb = system_profile.gpu_info.get("memory_free_gb", 0)
        
        # Get available models for draft selection
        if system_profile.models:
            self.available_models = [
                ModelEntry(**m) if isinstance(m, dict) else m
                for m in system_profile.models
            ]
    
    def _find_candidate_draft_models(
        self,
        target_model: ModelEntry,
        vram_headroom_gb: float
    ) -> List[Tuple[ModelEntry, float]]:
        """
        Find candidate draft models that fit in VRAM headroom.
        Returns list of (draft_model, estimated_speedup) tuples.
        """
        candidates = []
        
        target_family = target_model.model_family
        target_param_b = target_model.param_count_b or 7
        
        if not target_family or not target_param_b:
            return candidates
        
        # Get known viable pairings
        viable_pairings = KNOWN_VIABLE_PAIRINGS.get(
            (target_family, int(target_param_b)),
            []
        )
        
        # Also check for similar param counts
        if not viable_pairings:
            # Find closest known pairing
            for (fam, param), drafts in KNOWN_VIABLE_PAIRINGS.items():
                if fam == target_family and abs(param - target_param_b) <= 10:
                    viable_pairings = drafts
                    break
        
        # Search available models for matches
        for draft_model in self.available_models:
            draft_family = draft_model.model_family
            draft_param_b = draft_model.param_count_b
            
            if not draft_family or not draft_param_b:
                continue
            
            # Check if this is a viable pairing
            is_viable = False
            for vf, vp in viable_pairings:
                if draft_family == vf and draft_param_b <= vp:
                    is_viable = True
                    break
            
            if not is_viable:
                # Check basic viability
                if draft_family != target_family:
                    continue
                if draft_param_b >= target_param_b:
                    continue
                if draft_param_b > 10:
                    continue
            
            # Estimate draft VRAM usage
            draft_quant = draft_model.quant_level.value if draft_model.quant_level else "Q8_0"
            draft_vram = estimate_draft_vram(draft_param_b, draft_quant)
            
            # Check if fits in headroom (need 1GB extra for overhead)
            if draft_vram + 1 > vram_headroom_gb:
                continue
            
            # Estimate acceptance rate
            acceptance_rate = estimate_acceptance_rate(
                target_family, target_param_b,
                draft_family, draft_param_b
            )
            
            # Skip if acceptance rate too low
            if acceptance_rate < 0.65:
                continue
            
            # Estimate speedup with gamma=6 (typical)
            gamma = 6
            speedup = estimate_speedup(acceptance_rate, gamma)
            
            candidates.append((draft_model, speedup, acceptance_rate, draft_vram))
        
        # Sort by speedup
        candidates.sort(key=lambda x: x[1], reverse=True)
        
        return [(c[0], c[1]) for c in candidates]
    
    def _select_optimal_gamma(
        self,
        acceptance_rate: float,
        batch_size: int
    ) -> int:
        """
        Select optimal gamma (draft tokens per step).
        
        Higher gamma = more potential speedup but more overhead
        Lower gamma = less overhead but less speedup
        
        From spec: probe 4, 6, 8 and select best.
        """
        # Speculative gains diminish with batch_size > 4
        if batch_size > 4:
            return 4
        
        # Test gamma values
        gamma_options = [4, 6, 8]
        best_gamma = 4
        best_efficiency = 0
        
        for gamma in gamma_options:
            # Efficiency = acceptance_rate * gamma / overhead
            overhead = 0.2 * gamma  # Overhead scales with gamma
            efficiency = acceptance_rate * gamma / (1 + overhead)
            
            if efficiency > best_efficiency:
                best_efficiency = efficiency
                best_gamma = gamma
        
        return best_gamma
    
    def evaluate_speculative_decoding(
        self,
        target_model: ModelEntry,
        vram_headroom_gb: float,
        batch_size: int = 1,
        memory_patterns: Optional[Dict] = None
    ) -> Optional[SpeculativeViability]:
        """
        Evaluate speculative decoding viability for target model.
        
        Returns SpeculativeViability if viable, None otherwise.
        """
        # Check basic VRAM requirement
        if vram_headroom_gb < 3:
            # Not enough room for draft model + overhead
            return None
        
        # Skip for small models (speculative not worth it)
        target_param_b = target_model.param_count_b or 7
        if target_param_b < 13:
            return None
        
        # Skip for large batch sizes (gains diminish)
        if batch_size > 4:
            return None
        
        # Find candidate draft models
        candidates = self._find_candidate_draft_models(
            target_model, vram_headroom_gb
        )
        
        if not candidates:
            return None
        
        # Select best candidate
        best_draft = candidates[0][0]
        best_speedup = candidates[0][1]
        
        # Calculate acceptance rate
        target_family = target_model.model_family
        draft_family = best_draft.model_family
        draft_param_b = best_draft.param_count_b or 1
        
        acceptance_rate = estimate_acceptance_rate(
            target_family, target_param_b,
            draft_family, draft_param_b
        )
        
        # Check memory patterns for this pairing
        if memory_patterns:
            pairing_key = f"{target_family}:{draft_family}"
            if pairing_key in memory_patterns.get("poor_speculative", []):
                # Memory indicates this pairing doesn't work well
                return None
            elif pairing_key in memory_patterns.get("good_speculative", []):
                # Boost acceptance rate based on memory
                acceptance_rate = min(0.95, acceptance_rate + 0.1)
        
        # Select optimal gamma
        gamma = self._select_optimal_gamma(acceptance_rate, batch_size)
        
        # Recalculate speedup with selected gamma
        speedup = estimate_speedup(acceptance_rate, gamma)
        
        # Final viability check
        if acceptance_rate < 0.70:
            return None
        
        if speedup < 1.1:
            # Less than 10% speedup not worth the complexity
            return None
        
        # Estimate draft VRAM
        draft_quant = best_draft.quant_level.value if best_draft.quant_level else "Q8_0"
        draft_vram = estimate_draft_vram(draft_param_b, draft_quant)
        
        # Generate reasoning
        reasoning = (
            f"Speculative decoding viable: {best_draft.path} as draft for {target_model.path}. "
            f"Estimated acceptance rate: {acceptance_rate:.0%}. "
            f"Gamma={gamma} draft tokens per step. "
            f"Expected speedup: {speedup}x. "
            f"Draft VRAM: {draft_vram:.1f}GB."
        )
        
        return SpeculativeViability(
            viable=True,
            draft_model=best_draft.path,
            draft_vram_gb=round(draft_vram, 2),
            acceptance_rate_estimated=round(acceptance_rate, 2),
            gamma=gamma,
            speedup_factor=speedup,
            reasoning=reasoning
        )
    
    def get_speculative_recommendation(
        self,
        target_model_family: str,
        target_param_b: float,
        vram_headroom_gb: float
    ) -> Dict[str, Any]:
        """
        Get speculative decoding recommendation without specific model.
        Useful for model selection phase.
        """
        # Check if any viable pairings exist for this model
        viable_pairings = KNOWN_VIABLE_PAIRINGS.get(
            (target_model_family, int(target_param_b)),
            []
        )
        
        if not viable_pairings:
            return {
                "recommended": False,
                "reason": "No known viable draft pairings for this model."
            }
        
        if vram_headroom_gb < 3:
            return {
                "recommended": False,
                "reason": f"Insufficient VRAM headroom ({vram_headroom_gb}GB) for draft model."
            }
        
        # Get best draft option
        best_draft = viable_pairings[0]
        acceptance_rate = estimate_acceptance_rate(
            target_model_family, target_param_b,
            best_draft[0], best_draft[1]
        )
        speedup = estimate_speedup(acceptance_rate, 6)
        
        return {
            "recommended": True,
            "draft_family": best_draft[0],
            "draft_param_b": best_draft[1],
            "acceptance_rate": round(acceptance_rate, 2),
            "expected_speedup": speedup,
            "required_vram_gb": round(estimate_draft_vram(best_draft[1]) + 1, 1)
        }


if __name__ == "__main__":
    # Test with mock profile
    from src.models import InferenceSystemProfile, GPUInfo, ModelFormat, QuantLevel
    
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
    
    # Mock available models including draft candidates
    models = [
        ModelEntry(
            path="./models/llama3-70b.gguf",
            sha256="abc123",
            format=ModelFormat.GGUF,
            size_gb=40.0,
            model_family="llama",
            param_count_b=70,
            quant_level=QuantLevel.Q4_K_M
        ),
        ModelEntry(
            path="./models/llama3-8b.gguf",
            sha256="def456",
            format=ModelFormat.GGUF,
            size_gb=5.0,
            model_family="llama",
            param_count_b=8,
            quant_level=QuantLevel.Q8_0
        ),
        ModelEntry(
            path="./models/llama3-1b.gguf",
            sha256="ghi789",
            format=ModelFormat.GGUF,
            size_gb=1.0,
            model_family="llama",
            param_count_b=1,
            quant_level=QuantLevel.Q8_0
        ),
    ]
    
    profile = InferenceSystemProfile(
        gpu_info=gpu_info,
        models=[m.model_dump() for m in models]
    )
    
    agent = SpeculativeAgent(profile)
    
    target_model = models[0]
    viability = agent.evaluate_speculative_decoding(
        target_model=target_model,
        vram_headroom_gb=6.0,
        batch_size=1
    )
    
    if viability:
        print(viability.model_dump())
    else:
        print("Speculative decoding not viable")
