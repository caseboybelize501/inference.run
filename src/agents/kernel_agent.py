"""
Kernel Agent - Selects optimal attention kernel based on compute capability and available libraries.
Implements the kernel selection matrix from spec.
"""
from typing import Dict, Optional, Any
from src.models import (
    KernelSelection, AttentionKernel, InferenceSystemProfile, 
    CUDAInfo, RuntimeInfo
)


class KernelAgent:
    """
    Selects attention kernel and related settings based on:
    - Compute capability (Flash Attention 2/3 support)
    - Available libraries (flash-attn, xformers, triton)
    - Model architecture and context length
    - Memory patterns from previous runs
    """
    
    def __init__(self, system_profile: InferenceSystemProfile):
        self.profile = system_profile
        self.compute_cap = "0.0"
        self.flash_attn_available = False
        self.flash_attn_version = None
        self.xformers_available = False
        self.triton_available = False
        
        # Extract compute capability
        if system_profile.cuda_info:
            self.compute_cap = system_profile.cuda_info.get("compute_capability", "0.0")
        
        # Extract runtime availability
        runtimes = system_profile.runtimes or {}
        
        flash_attn = runtimes.get("flash_attn", {})
        if flash_attn.get("available", False):
            self.flash_attn_available = True
            self.flash_attn_version = flash_attn.get("version", "unknown")
        
        xformers = runtimes.get("xformers", {})
        if xformers.get("available", False):
            self.xformers_available = True
        
        triton = runtimes.get("triton", {})
        if triton.get("available", False):
            self.triton_available = True
    
    def _parse_compute_cap(self) -> tuple:
        """Parse compute capability into major.minor integers."""
        try:
            parts = self.compute_cap.split(".")
            major = int(parts[0])
            minor = int(parts[1]) if len(parts) > 1 else 0
            return major, minor
        except:
            return 0, 0
    
    def _supports_flash_attn_3(self) -> bool:
        """Check if Flash Attention 3 is supported (Ada Lovelace+)."""
        major, minor = self._parse_compute_cap()
        # FA3 requires compute cap >= 8.9 (Ada Lovelace) and flash-attn >= 2.6
        if major < 8 or (major == 8 and minor < 9):
            return False
        if not self.flash_attn_available:
            return False
        # Check version >= 2.6
        if self.flash_attn_version:
            try:
                version_parts = self.flash_attn_version.split(".")
                if int(version_parts[0]) > 2:
                    return True
                if int(version_parts[0]) == 2 and int(version_parts[1]) >= 6:
                    return True
            except:
                pass
        return False
    
    def _supports_flash_attn_2(self) -> bool:
        """Check if Flash Attention 2 is supported (Ampere+)."""
        major, minor = self._parse_compute_cap()
        # FA2 requires compute cap >= 8.0 (Ampere)
        if major < 8:
            return False
        return self.flash_attn_available
    
    def _supports_xformers(self) -> bool:
        """Check if xformers is available."""
        return self.xformers_available
    
    def _supports_triton(self) -> bool:
        """Check if Triton is available."""
        return self.triton_available
    
    def _select_chunk_size(self, context_len: int, vram_headroom_gb: float) -> Optional[int]:
        """
        Select chunked prefill chunk size based on context length and VRAM headroom.
        
        Larger chunks = better throughput but more VRAM
        Smaller chunks = lower VRAM but more overhead
        """
        if context_len <= 4096:
            # No chunking needed for short contexts
            return None
        
        # Determine chunk size based on VRAM headroom
        if vram_headroom_gb >= 8:
            return 2048  # Large chunks, max throughput
        elif vram_headroom_gb >= 4:
            return 1024  # Medium chunks
        elif vram_headroom_gb >= 2:
            return 512   # Small chunks, VRAM-conscious
        else:
            return 256   # Minimal chunks, VRAM-critical
    
    def _select_paged_block_size(self, vram_headroom_gb: float, context_len: int) -> int:
        """
        Select PagedAttention block size.
        
        Larger blocks = better throughput but less granular memory
        Smaller blocks = better memory efficiency but more overhead
        """
        if vram_headroom_gb >= 8:
            return 32  # Large blocks for max throughput
        elif vram_headroom_gb >= 4:
            return 16  # Balanced
        else:
            return 8   # Small blocks for VRAM efficiency
    
    def select_kernel(
        self,
        model_family: Optional[str] = None,
        param_count_b: float = 7,
        context_len: int = 8192,
        vram_headroom_gb: float = 4.0,
        memory_patterns: Optional[Dict] = None
    ) -> KernelSelection:
        """
        Select optimal attention kernel and settings.
        
        Decision tree (from spec):
        1. compute_cap >= 8.9 + flash_attn 2.6+ → Flash Attention 3
        2. compute_cap >= 8.0 + flash_attn → Flash Attention 2
        3. compute_cap >= 7.5 + xformers → xformers memory_efficient_attention
        4. Any + triton → Triton SDPA
        5. Fallback → torch SDPA / vanilla
        """
        reasoning_parts = []
        
        # Select attention kernel
        attention_kernel = AttentionKernel.VANILLA
        
        if self._supports_flash_attn_3():
            attention_kernel = AttentionKernel.FLASH_ATTN_3
            reasoning_parts.append("Flash Attention 3 selected (Ada Lovelace+ GPU with flash-attn >= 2.6).")
        elif self._supports_flash_attn_2():
            attention_kernel = AttentionKernel.FLASH_ATTN_2
            reasoning_parts.append("Flash Attention 2 selected (Ampere+ GPU with flash-attn).")
        elif self._supports_xformers():
            attention_kernel = AttentionKernel.XFORMERS
            reasoning_parts.append("xformers memory_efficient_attention selected (fallback kernel).")
        elif self._supports_triton():
            attention_kernel = AttentionKernel.TRITON_SDPA
            reasoning_parts.append("Triton SDPA selected (custom kernel fallback).")
        else:
            # Check if torch SDPA is available (PyTorch 2.0+)
            try:
                import torch
                if hasattr(torch.nn.functional, 'scaled_dot_product_attention'):
                    attention_kernel = AttentionKernel.TORCH_SDPA
                    reasoning_parts.append("PyTorch SDPA selected (built-in attention).")
                else:
                    reasoning_parts.append("Vanilla attention selected (no optimized kernels available).")
            except:
                reasoning_parts.append("Vanilla attention selected (PyTorch not available).")
        
        # Determine chunked prefill settings
        chunked_prefill = context_len > 4096
        chunk_size = self._select_chunk_size(context_len, vram_headroom_gb) if chunked_prefill else None
        
        if chunked_prefill:
            reasoning_parts.append(f"Chunked prefill enabled (context {context_len} > 4096) with chunk_size={chunk_size}.")
        
        # Determine PagedAttention settings
        # PagedAttention is beneficial for most workloads
        paged_attention = True
        paged_block_size = self._select_paged_block_size(vram_headroom_gb, context_len)
        
        reasoning_parts.append(f"PagedAttention enabled with block_size={paged_block_size}.")
        
        # Check memory patterns for kernel-specific issues
        if memory_patterns:
            kernel_key = f"kernel:{attention_kernel.value}"
            if kernel_key in memory_patterns.get("poor_performance", []):
                reasoning_parts.append(f"Note: {attention_kernel.value} showed poor performance in previous runs.")
        
        return KernelSelection(
            attention_kernel=attention_kernel,
            chunked_prefill=chunked_prefill,
            chunk_size=chunk_size,
            paged_attention=paged_attention,
            paged_block_size=paged_block_size,
            reasoning=" ".join(reasoning_parts)
        )
    
    def get_kernel_throughput_estimate(
        self,
        kernel: AttentionKernel,
        param_count_b: float,
        batch_size: int = 1
    ) -> float:
        """
        Estimate throughput multiplier for given kernel.
        Higher = better throughput.
        """
        # Base throughput inversely proportional to param count
        base = 100 / param_count_b
        
        # Kernel multipliers (relative performance)
        kernel_multipliers = {
            AttentionKernel.FLASH_ATTN_3: 1.3,  # ~30% faster than FA2
            AttentionKernel.FLASH_ATTN_2: 1.15,  # ~15% faster than xformers
            AttentionKernel.XFORMERS: 1.0,       # Baseline
            AttentionKernel.TRITON_SDPA: 0.95,   # Slightly slower than xformers
            AttentionKernel.TORCH_SDPA: 0.9,     # Built-in, decent
            AttentionKernel.VANILLA: 0.5,        # Slow fallback
        }
        
        multiplier = kernel_multipliers.get(kernel, 0.5)
        
        # Batch scaling (sublinear)
        batch_factor = batch_size ** 0.7
        
        return round(base * multiplier * batch_factor, 1)


if __name__ == "__main__":
    # Test with mock profile
    from src.models import InferenceSystemProfile, GPUInfo, CUDAInfo, RuntimeInfo
    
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
    
    runtimes = {
        "flash_attn": {"name": "flash_attn", "version": "2.6.0", "available": True, "backend_flags": ["flash_attn_3"]},
        "xformers": {"name": "xformers", "version": "0.0.23", "available": True, "backend_flags": []},
        "triton": {"name": "triton", "version": "2.1.0", "available": True, "backend_flags": []},
    }
    
    profile = InferenceSystemProfile(
        gpu_info=gpu_info,
        cuda_info=cuda_info,
        runtimes=runtimes
    )
    
    agent = KernelAgent(profile)
    selection = agent.select_kernel(
        model_family="llama",
        param_count_b=70,
        context_len=8192,
        vram_headroom_gb=4.0
    )
    
    print(selection.model_dump())
