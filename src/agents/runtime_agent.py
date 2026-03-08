"""
Runtime Agent - Selects optimal inference backend based on workload, model format, and hardware.
Implements the runtime backend selection matrix from spec.
"""
from typing import Dict, List, Optional, Any
from src.models import (
    RuntimeSelection, InferenceBackend, AttentionKernel,
    InferenceSystemProfile, ModelFormat, QuantLevel
)


# Backend capabilities matrix
BACKEND_CAPABILITIES = {
    InferenceBackend.VLLM: {
        "formats": [ModelFormat.SAFETENSORS, ModelFormat.AWQ, ModelFormat.GPTQ],
        "workloads": ["multi_user", "batch", "production"],
        "features": ["paged_attention", "continuous_batching", "chunked_prefill"],
        "min_vram_gb": 8,
        "max_batch": 64,
        "throughput_class": "high",
    },
    InferenceBackend.EXLLAMAV2: {
        "formats": [ModelFormat.EXL2, ModelFormat.GGUF],
        "workloads": ["single_user", "low_latency"],
        "features": ["custom_kernels", "exl2_native"],
        "min_vram_gb": 4,
        "max_batch": 4,
        "throughput_class": "very_high",
    },
    InferenceBackend.LLAMA_CPP: {
        "formats": [ModelFormat.GGUF],
        "workloads": ["single_user", "mixed", "quantization"],
        "features": ["quantization_flexibility", "cpu_offload", "metal_support"],
        "min_vram_gb": 2,
        "max_batch": 8,
        "throughput_class": "medium",
    },
    InferenceBackend.TABBY_API: {
        "formats": [ModelFormat.EXL2, ModelFormat.GGUF],
        "workloads": ["api_server", "openai_compatible"],
        "features": ["openai_api", "exl2_backend"],
        "min_vram_gb": 4,
        "max_batch": 8,
        "throughput_class": "high",
    },
    InferenceBackend.TENSORRT_LLM: {
        "formats": [ModelFormat.SAFETENSORS],
        "workloads": ["production", "static_batch"],
        "features": ["fp8_support", "cuda_graphs", "max_throughput"],
        "min_vram_gb": 16,
        "max_batch": 128,
        "throughput_class": "maximum",
        "requires": ["compute_cap_89"],  # Ada Lovelace+
    },
    InferenceBackend.OLLAMA: {
        "formats": [ModelFormat.GGUF],
        "workloads": ["single_user", "ease_of_use"],
        "features": ["simple_api", "model_management"],
        "min_vram_gb": 4,
        "max_batch": 4,
        "throughput_class": "medium",
    },
}

# Workload to backend priority mapping
WORKLOAD_PRIORITY = {
    "single_user": [
        InferenceBackend.EXLLAMAV2,
        InferenceBackend.LLAMA_CPP,
        InferenceBackend.OLLAMA,
        InferenceBackend.TABBY_API,
    ],
    "multi_user": [
        InferenceBackend.VLLM,
        InferenceBackend.TABBY_API,
        InferenceBackend.EXLLAMAV2,
    ],
    "batch": [
        InferenceBackend.VLLM,
        InferenceBackend.TENSORRT_LLM,
        InferenceBackend.EXLLAMAV2,
    ],
    "production": [
        InferenceBackend.TENSORRT_LLM,
        InferenceBackend.VLLM,
        InferenceBackend.TABBY_API,
    ],
    "low_latency": [
        InferenceBackend.EXLLAMAV2,
        InferenceBackend.LLAMA_CPP,
    ],
    "openai_compatible": [
        InferenceBackend.TABBY_API,
        InferenceBackend.VLLM,
    ],
}

# Format to backend priority mapping
FORMAT_PRIORITY = {
    ModelFormat.GGUF: [
        InferenceBackend.LLAMA_CPP,
        InferenceBackend.EXLLAMAV2,
        InferenceBackend.OLLAMA,
        InferenceBackend.TABBY_API,
    ],
    ModelFormat.EXL2: [
        InferenceBackend.EXLLAMAV2,
        InferenceBackend.TABBY_API,
    ],
    ModelFormat.SAFETENSORS: [
        InferenceBackend.VLLM,
        InferenceBackend.TENSORRT_LLM,
    ],
    ModelFormat.AWQ: [
        InferenceBackend.VLLM,
        InferenceBackend.TABBY_API,
    ],
    ModelFormat.GPTQ: [
        InferenceBackend.VLLM,
        InferenceBackend.EXLLAMAV2,
    ],
}


class RuntimeAgent:
    """
    Selects inference backend and configuration based on:
    - Workload type (single_user, multi_user, batch, production)
    - Model format (GGUF, EXL2, safetensors, AWQ, GPTQ)
    - VRAM budget
    - Available runtimes
    - Memory patterns from previous runs
    """
    
    def __init__(self, system_profile: InferenceSystemProfile):
        self.profile = system_profile
        self.available_runtimes: List[str] = []
        self.compute_cap = "0.0"
        self.vram_total_gb = 0
        
        # Extract available runtimes
        runtimes = system_profile.runtimes or {}
        for name, info in runtimes.items():
            if isinstance(info, dict) and info.get("available", False):
                self.available_runtimes.append(name)
            elif hasattr(info, "available") and info.available:
                self.available_runtimes.append(name)
        
        # Extract compute capability
        if system_profile.cuda_info:
            self.compute_cap = system_profile.cuda_info.get("compute_capability", "0.0")
        
        # Extract VRAM
        if system_profile.gpu_info:
            self.vram_total_gb = system_profile.gpu_info.get("memory_total_gb", 0)
    
    def _supports_tensorrt(self) -> bool:
        """Check if TensorRT-LLM is viable (compute cap >= 8.9)."""
        try:
            parts = self.compute_cap.split(".")
            major = int(parts[0])
            minor = int(parts[1]) if len(parts) > 1 else 0
            return major >= 8 and minor >= 9
        except:
            return False
    
    def _is_runtime_available(self, backend: InferenceBackend) -> bool:
        """Check if backend runtime is available."""
        backend_to_runtime = {
            InferenceBackend.VLLM: "vllm",
            InferenceBackend.EXLLAMAV2: "exllamav2",
            InferenceBackend.LLAMA_CPP: "llama_cpp",
            InferenceBackend.TABBY_API: "tabby_api",
            InferenceBackend.TENSORRT_LLM: "tensorrt_llm",
            InferenceBackend.OLLAMA: "ollama",
        }
        runtime_name = backend_to_runtime.get(backend, "")
        return runtime_name in self.available_runtimes
    
    def _get_launch_args(
        self,
        backend: InferenceBackend,
        model_path: str,
        batch_size: int,
        context_len: int,
        kv_cache_dtype: str,
        paged_attention: bool,
        chunked_prefill: bool,
        chunk_size: Optional[int]
    ) -> List[str]:
        """Generate backend-specific launch arguments."""
        args = []
        
        if backend == InferenceBackend.VLLM:
            args = [
                "--model", model_path,
                "--max-num-seqs", str(min(batch_size * 4, 64)),
                "--max-model-len", str(context_len),
                "--kv-cache-dtype", kv_cache_dtype.lower(),
            ]
            if paged_attention:
                args.extend(["--enable-chunked-prefill"])
            if chunked_prefill and chunk_size:
                args.extend(["--chunked-prefill-size", str(chunk_size)])
        
        elif backend == InferenceBackend.EXLLAMAV2:
            args = [
                "--model_path", model_path,
                "--max_seq_len", str(context_len),
            ]
            if kv_cache_dtype == "FP8":
                args.append("--quantized_kv_cache")
        
        elif backend == InferenceBackend.LLAMA_CPP:
            args = [
                "-m", model_path,
                "-c", str(context_len),
                "-b", str(batch_size),
                "-ngl", "99",  # Offload all layers to GPU
            ]
            if chunked_prefill:
                args.extend(["--chunked-prefill"])
        
        elif backend == InferenceBackend.TABBY_API:
            args = [
                "--model", model_path,
                "--max-seq-len", str(context_len),
            ]
        
        elif backend == InferenceBackend.TENSORRT_LLM:
            args = [
                "--model_dir", model_path,
                "--max_batch_size", str(batch_size),
                "--max_input_len", str(context_len),
            ]
        
        elif backend == InferenceBackend.OLLAMA:
            args = [
                "run", model_path.split("/")[-1].replace(".gguf", ""),
            ]
        
        return args
    
    def _select_kv_cache_dtype(
        self,
        vram_headroom_gb: float,
        context_len: int,
        fp8_support: bool
    ) -> str:
        """Select KV cache dtype based on VRAM headroom."""
        if vram_headroom_gb >= 8:
            return "FP16"  # Best quality
        elif vram_headroom_gb >= 4:
            if fp8_support:
                return "FP8"  # Good balance
            return "FP16"
        else:
            if fp8_support:
                return "FP8"  # VRAM-constrained
            return "FP16"  # Fallback
    
    def _estimate_throughput(
        self,
        backend: InferenceBackend,
        param_count_b: float,
        quant_level: str
    ) -> float:
        """Estimate decode throughput for backend."""
        # Base throughput inversely proportional to param count
        base_tps = 100 / param_count_b
        
        # Backend multipliers
        backend_multipliers = {
            InferenceBackend.TENSORRT_LLM: 1.4,
            InferenceBackend.EXLLAMAV2: 1.2,
            InferenceBackend.VLLM: 1.0,
            InferenceBackend.TABBY_API: 1.0,
            InferenceBackend.LLAMA_CPP: 0.9,
            InferenceBackend.OLLAMA: 0.8,
        }
        
        # Quant multipliers
        quant_multipliers = {
            "FP16": 0.5,
            "Q8_0": 0.7,
            "Q6_K": 0.8,
            "Q5_K_M": 0.9,
            "Q4_K_M": 1.0,
            "Q4_K_S": 1.0,
            "EXL2_4BPW": 1.0,
            "EXL2_3_5BPW": 1.1,
            "AWQ_4BIT": 1.0,
        }
        
        backend_mult = backend_multipliers.get(backend, 1.0)
        quant_mult = quant_multipliers.get(quant_level, 1.0)
        
        return round(base_tps * backend_mult * quant_mult, 1)
    
    def select_runtime(
        self,
        model_path: str,
        model_format: ModelFormat,
        param_count_b: float,
        quant_level: str,
        workload: str = "single_user",
        batch_size: int = 1,
        context_len: int = 8192,
        vram_headroom_gb: float = 4.0,
        attention_kernel: AttentionKernel = AttentionKernel.FLASH_ATTN_2,
        memory_patterns: Optional[Dict] = None
    ) -> RuntimeSelection:
        """
        Select optimal inference backend and configuration.
        
        Decision matrix (from spec):
        - single_user + GGUF → ExLlamaV2 or llama.cpp
        - multi_user + safetensors → vLLM with PagedAttention
        - production + static batch → TensorRT-LLM
        - OpenAI API → tabbyAPI
        """
        # Get candidate backends for this workload
        workload_candidates = WORKLOAD_PRIORITY.get(workload, [])
        
        # Get candidate backends for this format
        format_candidates = FORMAT_PRIORITY.get(model_format, [])
        
        # Score and rank backends
        scored_backends = []
        
        for backend in InferenceBackend:
            score = 0
            capabilities = BACKEND_CAPABILITIES.get(backend, {})
            
            # Check if runtime is available
            if not self._is_runtime_available(backend):
                continue
            
            # Check format support
            supported_formats = capabilities.get("formats", [])
            if model_format not in supported_formats:
                continue
            
            # Check workload match
            supported_workloads = capabilities.get("workloads", [])
            if workload not in supported_workloads:
                # Partial match if in workload_candidates
                if backend in workload_candidates:
                    score += 5
                else:
                    continue
            else:
                score += 10
            
            # Check VRAM requirements
            min_vram = capabilities.get("min_vram_gb", 0)
            if self.vram_total_gb < min_vram:
                continue
            
            # Check TensorRT requirements
            requires = capabilities.get("requires", [])
            if "compute_cap_89" in requires and not self._supports_tensorrt():
                continue
            
            # Prefer backends in workload priority list
            if backend in workload_candidates:
                score += 20 - workload_candidates.index(backend) * 3
            
            # Prefer backends in format priority list
            if backend in format_candidates:
                score += 15 - format_candidates.index(backend) * 2
            
            # Check memory patterns
            if memory_patterns:
                backend_key = f"backend:{backend.value}"
                if backend_key in memory_patterns.get("poor_performance", []):
                    score -= 20
                elif backend_key in memory_patterns.get("good_performance", []):
                    score += 10
            
            scored_backends.append((backend, score))
        
        # Sort by score
        scored_backends.sort(key=lambda x: x[1], reverse=True)
        
        if not scored_backends:
            # Fallback to llama.cpp (most flexible)
            selected_backend = InferenceBackend.LLAMA_CPP
            reasoning = "Fallback to llama.cpp - no better backend available."
        else:
            selected_backend = scored_backends[0][0]
            reasoning = f"Selected {selected_backend.value} for {workload} workload with {model_format.value} format."
        
        # Select KV cache dtype
        fp8_support = False
        if self.profile.cuda_info:
            fp8_support = self.profile.cuda_info.get("fp8_support", False)
        
        kv_cache_dtype = self._select_kv_cache_dtype(
            vram_headroom_gb, context_len, fp8_support
        )
        
        # Paged attention (enabled for most backends)
        paged_attention = selected_backend in [
            InferenceBackend.VLLM,
            InferenceBackend.EXLLAMAV2,
        ]
        
        # Chunked prefill (for long contexts)
        chunked_prefill = context_len > 4096
        chunk_size = chunk_size if (chunk_size := context_len // 8) >= 512 else 512
        if not chunked_prefill:
            chunk_size = None
        
        # Generate launch args
        launch_args = self._get_launch_args(
            backend=selected_backend,
            model_path=model_path,
            batch_size=batch_size,
            context_len=context_len,
            kv_cache_dtype=kv_cache_dtype,
            paged_attention=paged_attention,
            chunked_prefill=chunked_prefill,
            chunk_size=chunk_size
        )
        
        # Estimate throughput
        predicted_tps = self._estimate_throughput(
            selected_backend, param_count_b, quant_level
        )
        
        # Speculative decoding (handled by SpeculativeAgent, but we provide hooks)
        speculative_draft = None
        speculative_gamma = None
        
        return RuntimeSelection(
            backend=selected_backend,
            launch_args=launch_args,
            attention_kernel=attention_kernel,
            speculative_draft_model=speculative_draft,
            speculative_gamma=speculative_gamma,
            kv_cache_dtype=kv_cache_dtype,
            paged_attention=paged_attention,
            chunked_prefill=chunked_prefill,
            chunk_size=chunk_size,
            predicted_decode_tps=predicted_tps,
            memory_config_used=None
        )


if __name__ == "__main__":
    # Test with mock profile
    from src.models import InferenceSystemProfile, GPUInfo, CUDAInfo
    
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
        "vllm": {"name": "vllm", "version": "0.2.0", "available": True, "backend_flags": []},
        "exllamav2": {"name": "exllamav2", "version": "0.0.18", "available": True, "backend_flags": []},
        "llama_cpp": {"name": "llama_cpp", "version": "0.2.0", "available": True, "backend_flags": ["cuda"]},
    }
    
    profile = InferenceSystemProfile(
        gpu_info=gpu_info,
        cuda_info=cuda_info,
        runtimes=runtimes
    )
    
    agent = RuntimeAgent(profile)
    selection = agent.select_runtime(
        model_path="./models/llama3-70b.gguf",
        model_format=ModelFormat.GGUF,
        param_count_b=70,
        quant_level="Q4_K_M",
        workload="single_user",
        batch_size=1,
        context_len=8192,
        vram_headroom_gb=4.0,
        attention_kernel=AttentionKernel.FLASH_ATTN_2
    )
    
    print(selection.model_dump())
