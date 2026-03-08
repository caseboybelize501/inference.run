"""
Mem Agent - KV cache strategy optimization.
Tests and recommends optimal KV cache settings for given VRAM and context.
"""
from typing import Dict, List, Optional, Any, Tuple
from src.models import (
    InferenceSystemProfile, GPUInfo, CUDAInfo
)


# KV cache dtype options
KV_CACHE_DTYPES = {
    "FP16": {"bytes": 2, "quality": 1.0, "name": "FP16"},
    "FP8": {"bytes": 1, "quality": 0.98, "name": "FP8"},
    "INT8": {"bytes": 1, "quality": 0.95, "name": "INT8"},
}

# PagedAttention block sizes
PAGED_BLOCK_SIZES = [8, 16, 32]

# Chunked prefill chunk sizes
CHUNK_SIZES = [256, 512, 1024, 2048]


class MemAgent:
    """
    Optimizes KV cache strategy based on:
    - VRAM headroom
    - Target context length
    - Model architecture
    - PCIe bandwidth for CPU offload
    
    Tests and recommends:
    - KV cache dtype (FP16 vs FP8 vs INT8)
    - PagedAttention block size (8/16/32)
    - Chunked prefill chunk size
    - Prefix caching strategy
    - CPU offload threshold
    """
    
    def __init__(self, system_profile: InferenceSystemProfile):
        self.profile = system_profile
        self.vram_total_gb = 0
        self.pcie_bandwidth_gb_s = 32.0  # Default PCIe 4.0 x16
        self.ram_bandwidth_gb_s = 50.0  # Default DDR5
        self.fp8_support = False
        
        if system_profile.gpu_info:
            self.vram_total_gb = system_profile.gpu_info.get("memory_total_gb", 0)
            self.pcie_bandwidth_gb_s = system_profile.gpu_info.get("pcie_bandwidth_gb_s", 32.0)
        
        if system_profile.cuda_info:
            self.fp8_support = system_profile.cuda_info.get("fp8_support", False)
        
        if system_profile.system_ram:
            self.ram_bandwidth_gb_s = system_profile.system_ram.get("theoretical_bandwidth_gb_s", 50.0)
    
    def _compute_kv_cache_size(
        self,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        context_len: int,
        batch_size: int,
        dtype_bytes: int
    ) -> float:
        """
        Compute KV cache size in GB.
        
        KV cache = 2 (K + V) × layers × heads × head_dim × context × batch × dtype_bytes
        """
        kv_bytes = (
            2 * num_layers * num_heads * head_dim * context_len * batch_size * dtype_bytes
        )
        return kv_bytes / (1024 ** 3)
    
    def _estimate_model_arch(self, param_count_b: float) -> Tuple[int, int, int]:
        """
        Estimate model architecture from parameter count.
        Returns (num_layers, num_heads, head_dim).
        """
        if param_count_b <= 3:
            return (24, 32, 100)
        elif param_count_b <= 8:
            return (32, 32, 128)
        elif param_count_b <= 14:
            return (40, 40, 128)
        elif param_count_b <= 35:
            return (48, 56, 128)
        elif param_count_b <= 45:
            return (40, 48, 128)
        else:  # 70B+
            return (80, 64, 128)
    
    def _select_kv_dtype(
        self,
        vram_headroom_gb: float,
        kv_cache_gb: float,
        quality_priority: bool = False
    ) -> str:
        """
        Select KV cache dtype based on VRAM constraints.
        """
        # If we have plenty of headroom, use FP16 for best quality
        if vram_headroom_gb >= 8:
            return "FP16"
        
        # If FP8 is supported and would help, use it
        if self.fp8_support and kv_cache_gb > vram_headroom_gb * 0.5:
            return "FP8"
        
        # If tight on VRAM, use INT8
        if kv_cache_gb > vram_headroom_gb * 0.7:
            return "INT8"
        
        # Default to FP16
        return "FP16"
    
    def _select_paged_block_size(
        self,
        vram_headroom_gb: float,
        context_len: int,
        batch_size: int
    ) -> int:
        """
        Select PagedAttention block size.
        
        Larger blocks = better throughput, less granular memory
        Smaller blocks = better memory efficiency, more overhead
        """
        # For large contexts, smaller blocks are more efficient
        if context_len > 16384:
            if vram_headroom_gb < 4:
                return 8  # Most efficient
            return 16  # Balanced
        
        # For small contexts, larger blocks are fine
        if context_len <= 4096:
            return 32  # Max throughput
        
        # Medium contexts
        if vram_headroom_gb >= 8:
            return 32
        elif vram_headroom_gb >= 4:
            return 16
        else:
            return 8
    
    def _select_chunk_size(
        self,
        context_len: int,
        vram_headroom_gb: float,
        model_param_b: float
    ) -> Optional[int]:
        """
        Select chunked prefill chunk size.
        
        Chunked prefill is only needed for long contexts (> 4096).
        Larger chunks = better throughput but more VRAM.
        """
        if context_len <= 4096:
            return None  # No chunking needed
        
        # Base chunk size on VRAM headroom
        if vram_headroom_gb >= 8:
            return 2048  # Max throughput
        elif vram_headroom_gb >= 4:
            return 1024  # Balanced
        elif vram_headroom_gb >= 2:
            return 512   # VRAM-conscious
        else:
            return 256   # Minimal VRAM
    
    def _compute_cpu_offload_threshold(
        self,
        kv_cache_gb: float,
        vram_headroom_gb: float
    ) -> Optional[int]:
        """
        Compute context length threshold for CPU offload.
        
        If KV cache exceeds VRAM headroom, offload to CPU RAM via PCIe.
        Returns context length threshold, or None if offload not needed.
        """
        if kv_cache_gb <= vram_headroom_gb:
            return None  # No offload needed
        
        # Calculate max context that fits in VRAM
        ratio = vram_headroom_gb / kv_cache_gb
        return ratio  # Returns fraction of context that fits
    
    def _estimate_offload_latency(
        self,
        kv_size_gb: float,
        offload_to_cpu: bool
    ) -> float:
        """
        Estimate latency impact of CPU offload.
        
        PCIe 4.0 x16: ~32 GB/s
        PCIe 5.0 x16: ~64 GB/s
        
        Latency = size / bandwidth
        """
        if not offload_to_cpu:
            return 0
        
        # Use minimum of PCIe and RAM bandwidth
        effective_bw = min(self.pcie_bandwidth_gb_s, self.ram_bandwidth_gb_s)
        
        # Round-trip (read + write)
        latency_s = (kv_size_gb * 2) / effective_bw
        
        return latency_s * 1000  # Convert to ms
    
    def optimize_kv_cache(
        self,
        param_count_b: float,
        context_length: int,
        batch_size: int = 1,
        vram_headroom_gb: float = 4.0,
        quality_priority: bool = False,
        memory_patterns: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        Optimize KV cache strategy for given parameters.
        
        Returns comprehensive optimization recommendations.
        """
        # Estimate model architecture
        num_layers, num_heads, head_dim = self._estimate_model_arch(param_count_b)
        
        # Compute baseline KV cache size (FP16)
        kv_fp16_gb = self._compute_kv_cache_size(
            num_layers, num_heads, head_dim,
            context_length, batch_size, 2
        )
        
        # Select KV cache dtype
        kv_dtype = self._select_kv_dtype(
            vram_headroom_gb, kv_fp16_gb, quality_priority
        )
        kv_dtype_bytes = KV_CACHE_DTYPES[kv_dtype]["bytes"]
        
        # Compute actual KV cache size with selected dtype
        kv_cache_gb = self._compute_kv_cache_size(
            num_layers, num_heads, head_dim,
            context_length, batch_size, kv_dtype_bytes
        )
        
        # Select PagedAttention block size
        paged_block_size = self._select_paged_block_size(
            vram_headroom_gb, context_length, batch_size
        )
        
        # Select chunked prefill chunk size
        chunk_size = self._select_chunk_size(
            context_length, vram_headroom_gb, param_count_b
        )
        
        # Determine if CPU offload is needed
        offload_threshold = self._compute_cpu_offload_threshold(
            kv_cache_gb, vram_headroom_gb
        )
        offload_to_cpu = offload_threshold is not None
        
        # Estimate offload latency impact
        offload_latency_ms = self._estimate_offload_latency(
            kv_cache_gb, offload_to_cpu
        )
        
        # Prefix caching recommendation
        # Enable for multi-turn conversations
        prefix_caching = batch_size == 1 and context_length > 4096
        
        # Generate reasoning
        reasoning_parts = []
        reasoning_parts.append(f"KV cache dtype: {kv_dtype} ({kv_dtype_bytes}B/elem) selected for {vram_headroom_gb:.1f}GB headroom.")
        reasoning_parts.append(f"KV cache size: {kv_cache_gb:.2f}GB at context={context_length}, batch={batch_size}.")
        reasoning_parts.append(f"PagedAttention block_size={paged_block_size} for memory efficiency.")
        
        if chunk_size:
            reasoning_parts.append(f"Chunked prefill enabled with chunk_size={chunk_size}.")
        else:
            reasoning_parts.append("Chunked prefill not needed (context <= 4096).")
        
        if offload_to_cpu:
            reasoning_parts.append(f"CPU offload recommended for context > {int(context_length * offload_threshold)}. Latency impact: {offload_latency_ms:.1f}ms.")
        else:
            reasoning_parts.append("KV cache fits in VRAM - no CPU offload needed.")
        
        # Check memory patterns
        if memory_patterns:
            dtype_key = f"kv_dtype:{kv_dtype}"
            if dtype_key in memory_patterns.get("poor_kv_performance", []):
                reasoning_parts.append(f"Note: {kv_dtype} showed issues in previous runs.")
        
        return {
            "kv_cache_dtype": kv_dtype,
            "kv_cache_bytes_per_elem": kv_dtype_bytes,
            "kv_cache_size_gb": round(kv_cache_gb, 2),
            "paged_attention": True,
            "paged_block_size": paged_block_size,
            "chunked_prefill": chunk_size is not None,
            "chunk_size": chunk_size,
            "prefix_caching": prefix_caching,
            "cpu_offload_recommended": offload_to_cpu,
            "cpu_offload_context_threshold": int(context_length * offload_threshold) if offload_threshold else None,
            "offload_latency_ms": round(offload_latency_ms, 1),
            "vram_headroom_after_kv": round(vram_headroom_gb - kv_cache_gb, 2),
            "reasoning": " ".join(reasoning_parts)
        }
    
    def simulate_kv_cache_strategies(
        self,
        param_count_b: float,
        context_lengths: List[int],
        batch_sizes: List[int],
        vram_headroom_gb: float
    ) -> List[Dict[str, Any]]:
        """
        Simulate multiple KV cache strategies for comparison.
        Useful for benchmark planning.
        """
        results = []
        
        for ctx in context_lengths:
            for bs in batch_sizes:
                result = self.optimize_kv_cache(
                    param_count_b=param_count_b,
                    context_length=ctx,
                    batch_size=bs,
                    vram_headroom_gb=vram_headroom_gb
                )
                result["context_length"] = ctx
                result["batch_size"] = bs
                results.append(result)
        
        return results
    
    def get_pcie_offload_model(self) -> Dict[str, float]:
        """
        Get PCIe offload bandwidth model.
        
        Returns bandwidth estimates for different PCIe configurations.
        """
        return {
            "pcie_3_0_x16": 16.0,  # GB/s
            "pcie_4_0_x16": 32.0,
            "pcie_5_0_x16": 64.0,
            "pcie_4_0_x8": 16.0,
            "pcie_5_0_x8": 32.0,
            "current_estimate": self.pcie_bandwidth_gb_s,
            "ram_bandwidth": self.ram_bandwidth_gb_s,
            "effective_offload_bw": min(self.pcie_bandwidth_gb_s, self.ram_bandwidth_gb_s),
        }


if __name__ == "__main__":
    # Test with mock profile
    from src.models import InferenceSystemProfile, GPUInfo, CUDAInfo, SystemRAMInfo
    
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
    
    cuda_info = CUDAInfo(
        cuda_version="12.1",
        compute_capability="8.9",
        sm_count=128,
        total_memory_bytes=24 * 1024**3,
        bf16_support=True,
        fp8_support=True,
        flash_sdp_enabled=True
    )
    
    ram_info = SystemRAMInfo(
        total_gb=128.0,
        available_gb=100.0,
        ddr_generation="DDR5",
        speed_mhz=6400,
        channel_count=2,
        theoretical_bandwidth_gb_s=102.4
    )
    
    profile = InferenceSystemProfile(
        gpu_info=gpu_info,
        cuda_info=cuda_info,
        system_ram=ram_info
    )
    
    agent = MemAgent(profile)
    
    result = agent.optimize_kv_cache(
        param_count_b=70,
        context_length=8192,
        batch_size=1,
        vram_headroom_gb=6.0
    )
    
    import json
    print(json.dumps(result, indent=2))
