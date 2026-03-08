"""
Core data models for the Autonomous GPU Inference Runtime Jarvis.
All Pydantic models for type-safe data structures.
"""
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from enum import Enum
from datetime import datetime


# ============== GPU Hardware Models ==============

class GPUInfo(BaseModel):
    name: str
    uuid: Optional[str] = None
    memory_total_gb: float
    memory_free_gb: float
    compute_capability: str
    sm_clock_max_mhz: int
    memory_clock_max_mhz: int
    power_limit_w: int
    pcie_link_gen: int
    pcie_link_width: int
    memory_bandwidth_gb_s: float
    pcie_bandwidth_gb_s: float
    bf16_support: bool
    fp8_support: bool
    flash_attn_support: bool

    class Config:
        json_schema_extra = {
            "example": {
                "name": "NVIDIA GeForce RTX 4090",
                "memory_total_gb": 24.0,
                "memory_free_gb": 22.5,
                "compute_capability": "8.9",
                "sm_clock_max_mhz": 2520,
                "memory_clock_max_mhz": 1313,
                "power_limit_w": 450,
                "pcie_link_gen": 4,
                "pcie_link_width": 16,
                "memory_bandwidth_gb_s": 1008.0,
                "pcie_bandwidth_gb_s": 32.0,
                "bf16_support": True,
                "fp8_support": True,
                "flash_attn_support": True
            }
        }


class SystemRAMInfo(BaseModel):
    total_gb: float
    available_gb: float
    ddr_generation: str
    speed_mhz: int
    channel_count: int
    theoretical_bandwidth_gb_s: float


class NVMeInfo(BaseModel):
    device: str
    model: str
    capacity_gb: int
    read_bw_mb_s: float
    load_estimate_s_per_gb: float


class CUDAInfo(BaseModel):
    cuda_version: str
    compute_capability: str
    sm_count: int
    total_memory_bytes: int
    bf16_support: bool
    fp8_support: bool
    flash_sdp_enabled: bool


class RuntimeInfo(BaseModel):
    name: str
    version: Optional[str]
    available: bool
    backend_flags: List[str] = []


# ============== Model Catalog Models ==============

class ModelFormat(str, Enum):
    GGUF = "gguf"
    SAFETENSORS = "safetensors"
    EXL2 = "exl2"
    AWQ = "awq"
    GPTQ = "gptq"
    BINARY = "bin"


class QuantLevel(str, Enum):
    Q2_K = "Q2_K"
    Q3_K_S = "Q3_K_S"
    Q3_K_M = "Q3_K_M"
    Q3_K_L = "Q3_K_L"
    Q4_0 = "Q4_0"
    Q4_K_S = "Q4_K_S"
    Q4_K_M = "Q4_K_M"
    Q5_0 = "Q5_0"
    Q5_K_S = "Q5_K_S"
    Q5_K_M = "Q5_K_M"
    Q6_K = "Q6_K"
    Q8_0 = "Q8_0"
    FP16 = "FP16"
    EXL2_2BPW = "2.0bpw"
    EXL2_2_5BPW = "2.5bpw"
    EXL2_3BPW = "3.0bpw"
    EXL2_3_5BPW = "3.5bpw"
    EXL2_4BPW = "4.0bpw"
    EXL2_5BPW = "5.0bpw"
    EXL2_6BPW = "6.0bpw"
    AWQ_4BIT = "4bit"
    GPTQ_4BIT = "4bit"


class ModelEntry(BaseModel):
    path: str
    sha256: str
    format: ModelFormat
    size_gb: float
    model_family: Optional[str] = None
    param_count_b: Optional[float] = None
    quant_level: Optional[QuantLevel] = None
    hidden_size: Optional[int] = None
    num_layers: Optional[int] = None
    num_heads: Optional[int] = None
    vocab_size: Optional[int] = None


# ============== VRAM Budget Models ==============

class VRAMBudget(BaseModel):
    total_vram_gb: float
    model_vram_gb: float
    kv_cache_vram_gb: float
    overhead_gb: float = 1.5
    headroom_gb: float
    fits: bool
    cpu_offload_recommended: bool

    @classmethod
    def compute(
        cls,
        total_vram_gb: float,
        param_count_b: float,
        bytes_per_param: float,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        context_len: int,
        batch_size: int,
        kv_dtype_bytes: int = 2
    ) -> "VRAMBudget":
        model_vram = param_count_b * 1e9 * bytes_per_param / (1024 ** 3)
        kv_vram = (
            2 * num_layers * num_heads * head_dim * context_len * batch_size 
            * kv_dtype_bytes / (1024 ** 3)
        )
        overhead = 1.5
        headroom = total_vram_gb - model_vram - kv_vram - overhead
        fits = headroom >= 1.5
        cpu_offload = kv_vram > headroom
        return cls(
            total_vram_gb=total_vram_gb,
            model_vram_gb=round(model_vram, 2),
            kv_cache_vram_gb=round(kv_vram, 2),
            overhead_gb=overhead,
            headroom_gb=round(headroom, 2),
            fits=fits,
            cpu_offload_recommended=cpu_offload
        )


# ============== Quantization Selection Models ==============

class QuantSelection(BaseModel):
    quant_format: str
    quant_level: str
    bytes_per_param: float
    vram_model_gb: float
    vram_kv_gb: float
    vram_headroom_gb: float
    predicted_decode_tps: float
    ppl_risk: str  # low, medium, high
    memory_pattern_used: Optional[str]
    reasoning: str
    coherence_risk: bool


# ============== Kernel Selection Models ==============

class AttentionKernel(str, Enum):
    FLASH_ATTN_3 = "flash_attn_3"
    FLASH_ATTN_2 = "flash_attn_2"
    XFORMERS = "xformers"
    TRITON_SDPA = "triton_sdpa"
    TORCH_SDPA = "torch_sdpa"
    VANILLA = "vanilla"


class KernelSelection(BaseModel):
    attention_kernel: AttentionKernel
    chunked_prefill: bool
    chunk_size: Optional[int]
    paged_attention: bool
    paged_block_size: Optional[int]
    reasoning: str


# ============== Runtime Selection Models ==============

class InferenceBackend(str, Enum):
    VLLM = "vllm"
    EXLLAMAV2 = "exllamav2"
    LLAMA_CPP = "llama_cpp"
    TABBY_API = "tabby_api"
    TENSORRT_LLM = "tensorrt_llm"
    OLLAMA = "ollama"


class RuntimeSelection(BaseModel):
    backend: InferenceBackend
    launch_args: List[str]
    attention_kernel: AttentionKernel
    speculative_draft_model: Optional[str]
    speculative_gamma: Optional[int]
    kv_cache_dtype: str
    paged_attention: bool
    chunked_prefill: bool
    chunk_size: Optional[int]
    predicted_decode_tps: float
    memory_config_used: Optional[str]


# ============== Speculative Decoding Models ==============

class SpeculativeViability(BaseModel):
    viable: bool
    draft_model: str
    draft_vram_gb: float
    acceptance_rate_estimated: float
    gamma: int
    speedup_factor: float
    reasoning: str


# ============== Benchmark Models ==============

class BenchmarkRun(BaseModel):
    batch_size: int
    context_length: int
    prompt_length: int
    prefill_tps: float
    decode_tps: float
    ttft_ms: float
    vram_used_gb: float
    power_w: float
    gpu_util_pct: float
    memory_bw_util_pct: float
    efficiency: float  # tokens per watt


class BenchmarkResult(BaseModel):
    config_hash: str
    model_path: str
    backend: str
    quant_format: str
    runs: List[BenchmarkRun]
    peak_decode_tps: float
    peak_at_batch: int
    peak_at_ctx: int
    memory_bound_regime: bool
    compute_bound_regime: bool
    avg_power_w: float
    avg_efficiency: float


class ValidationStageResult(BaseModel):
    stage: int
    name: str
    passed: bool
    details: str


class ValidationCycle(BaseModel):
    cycle_number: int
    timestamp: datetime
    stages: List[ValidationStageResult]
    all_passed: bool


# ============== Memory/Learning Models ==============

class ConfigPerfEntry(BaseModel):
    gpu_name: str
    vram_gb: float
    model_family: str
    param_count_b: float
    quant_format: str
    quant_level: str
    backend: str
    attention_kernel: str
    batch_size: int
    context_len: int
    prefill_tps: float
    decode_tps: float
    ttft_ms: float
    vram_used_gb: float
    power_w: float
    ppl_delta: float
    cycles_to_stable: int


class QuantOutcomeEntry(BaseModel):
    model_family: str
    source_quant: str
    target_quant: str
    ppl_delta: float
    coherence_degradation: bool
    vram_savings_gb: float
    decode_tps_delta_pct: float
    failure_modes: List[str] = []


# ============== System Profile Models ==============

class ServerStatus(BaseModel):
    ollama: bool
    vllm: bool
    gradio: bool
    tabby_api: bool
    lm_studio: bool
    tabby: bool


class InferenceSystemProfile(BaseModel):
    gpu_info: Optional[GPUInfo] = None
    system_ram: Optional[SystemRAMInfo] = None
    nvme_info: Optional[NVMeInfo] = None
    cuda_info: Optional[CUDAInfo] = None
    runtimes: Dict[str, RuntimeInfo] = {}
    models: List[ModelEntry] = []
    server_status: Optional[ServerStatus] = None
    validated: bool = False
    validation_errors: List[str] = []

    class Config:
        json_schema_extra = {
            "example": {
                "gpu_info": {
                    "name": "NVIDIA GeForce RTX 4090",
                    "memory_total_gb": 24.0,
                    "memory_free_gb": 22.5,
                    "compute_capability": "8.9"
                },
                "system_ram": {
                    "total_gb": 128.0,
                    "available_gb": 100.0
                },
                "validated": True
            }
        }


# ============== API Request/Response Models ==============

class OptimizeRequest(BaseModel):
    model: str
    context: int = 8192
    workload: str = "single_user"  # single_user, multi_user, batch, production
    batch_size: int = 1
    target_quant: Optional[str] = None


class OptimizeResponse(BaseModel):
    quant_selection: QuantSelection
    kernel_selection: KernelSelection
    runtime_selection: RuntimeSelection
    speculative: Optional[SpeculativeViability]
    vram_budget: VRAMBudget
    estimated_tps: float
    confidence: float


class EstimateRequest(BaseModel):
    model: str
    quant: str
    context: int


class EstimateResponse(BaseModel):
    predicted_tps: float
    vram_required_gb: float
    fits: bool
    confidence: float


class HealthResponse(BaseModel):
    gpu_detected: bool
    vram_free_gb: float
    runtimes_available: List[str]
    consecutive_passes: int
    memory_hit_rate: float
    system_validated: bool
