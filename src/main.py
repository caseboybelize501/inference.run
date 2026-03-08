"""
Autonomous GPU Inference Runtime Jarvis - Main API
FastAPI application with all endpoints for hardware scanning, optimization, benchmarking, and learning.
"""
import os
import sys
import json
import hashlib
from typing import Dict, List, Optional, Any
from datetime import datetime

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import (
    InferenceSystemProfile, OptimizeRequest, OptimizeResponse,
    EstimateRequest, EstimateResponse, HealthResponse,
    QuantSelection, KernelSelection, RuntimeSelection,
    SpeculativeViability, VRAMBudget, BenchmarkResult
)
from src.bootstrap.system_profile import build_system_profile
from src.bootstrap.dedup_registry import get_registry
from src.agents.quant_agent import QuantAgent
from src.agents.kernel_agent import KernelAgent
from src.agents.runtime_agent import RuntimeAgent
from src.agents.speculative_agent import SpeculativeAgent
from src.agents.mem_agent import MemAgent
from src.agents.bench_agent import BenchAgent
from src.agents.learn_agent import LearnAgent
from src.kernel.flash_attn_probe import probe_all_kernels

# Initialize FastAPI app
app = FastAPI(
    title="Autonomous GPU Inference Runtime Jarvis",
    description="Self-optimizing inference runtime for consumer GPUs",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
_system_profile: Optional[InferenceSystemProfile] = None
_learn_agent: Optional[LearnAgent] = None
_bench_agent: Optional[BenchAgent] = None
_registry = None

# Active optimization runs
_optimization_runs: Dict[str, Dict[str, Any]] = {}


def get_system_profile() -> InferenceSystemProfile:
    """Get or build system profile (lazy initialization)."""
    global _system_profile
    if _system_profile is None:
        print("Building system profile (first request)...")
        _system_profile = build_system_profile()
        global _bench_agent
        _bench_agent = BenchAgent(_system_profile)
        print(f"GPU: {_system_profile.gpu_info.name if _system_profile.gpu_info else 'None detected'}")
    return _system_profile


def get_learn_agent() -> LearnAgent:
    """Get or create learn agent."""
    global _learn_agent
    if _learn_agent is None:
        _learn_agent = LearnAgent()
    return _learn_agent


def get_bench_agent() -> BenchAgent:
    """Get or create bench agent."""
    global _bench_agent
    if _bench_agent is None:
        profile = get_system_profile()
        _bench_agent = BenchAgent(profile)
    return _bench_agent


def get_registry():
    """Get dedup registry."""
    global _registry
    if _registry is None:
        _registry = get_registry()
    return _registry


# ============== Health & Profile Endpoints ==============

@app.get("/health", response_model=HealthResponse)
def health_check():
    """
    Health check endpoint.
    Returns system status including GPU, VRAM, and runtimes.
    """
    profile = get_system_profile()
    
    gpu_detected = profile.gpu_info is not None
    vram_free_gb = profile.gpu_info.memory_free_gb if profile.gpu_info else 0
    
    runtimes_available = []
    for name, info in (profile.runtimes or {}).items():
        if isinstance(info, dict) and info.get("available", False):
            runtimes_available.append(name)
        elif hasattr(info, "available") and info.available:
            runtimes_available.append(name)
    
    bench_agent = get_bench_agent()
    validation_summary = bench_agent.get_validation_summary()
    
    learn_agent = get_learn_agent()
    memory_stats = learn_agent.get_all_stats()
    total_memory_entries = sum(
        v.get("total_entries", v.get("total_samples", v.get("total_nodes", 0)))
        for v in memory_stats.values()
    )
    memory_hit_rate = min(0.95, total_memory_entries * 0.05)
    
    return HealthResponse(
        gpu_detected=gpu_detected,
        vram_free_gb=round(vram_free_gb, 1),
        runtimes_available=runtimes_available,
        consecutive_passes=validation_summary.get("consecutive_passes", 0),
        memory_hit_rate=round(memory_hit_rate, 2),
        system_validated=profile.validated
    )


@app.get("/api/system/profile")
def get_system_profile_endpoint():
    """
    Get complete system profile.
    Returns hardware, runtime, and model information.
    """
    profile = get_system_profile()
    return profile.model_dump()


@app.get("/api/gpu/status")
def gpu_status():
    """
    Get live GPU status.
    Returns current VRAM, power, and utilization.
    """
    profile = get_system_profile()
    
    if not profile.gpu_info:
        return {"error": "No GPU detected"}
    
    # In production, would poll real-time via pynvml
    return {
        "name": profile.gpu_info.name,
        "memory_total_gb": profile.gpu_info.memory_total_gb,
        "memory_free_gb": profile.gpu_info.memory_free_gb,
        "memory_used_gb": round(
            profile.gpu_info.memory_total_gb - profile.gpu_info.memory_free_gb, 2
        ),
        "compute_capability": profile.gpu_info.compute_capability,
        "memory_bandwidth_gb_s": profile.gpu_info.memory_bandwidth_gb_s,
        "pcie_bandwidth_gb_s": profile.gpu_info.pcie_bandwidth_gb_s,
        "bf16_support": profile.gpu_info.bf16_support,
        "fp8_support": profile.gpu_info.fp8_support,
    }


@app.get("/api/models/catalog")
def model_catalog():
    """
    Get indexed model catalog.
    Returns all discovered models with metadata.
    """
    profile = get_system_profile()
    return {
        "models": profile.models or [],
        "total_count": len(profile.models) if profile.models else 0
    }


# ============== Optimization Endpoints ==============

@app.post("/api/runtime/optimize", response_model=OptimizeResponse)
def optimize_runtime(request: OptimizeRequest):
    """
    Optimize runtime configuration for given model and workload.
    
    Args:
        model: Path to model file
        context: Target context length
        workload: Workload type (single_user, multi_user, batch, production)
        batch_size: Target batch size
        target_quant: Optional target quantization level
    
    Returns:
        Complete optimization including quantization, kernel, runtime selections.
    """
    profile = get_system_profile()
    
    if not profile.validated:
        raise HTTPException(
            status_code=400,
            detail=f"System not validated: {profile.validation_errors}"
        )
    
    # Find model in catalog
    model_entry = None
    for m in (profile.models or []):
        if isinstance(m, dict):
            if m.get("path") == request.model or request.model in m.get("path", ""):
                model_entry = m
                break
        elif hasattr(m, "path"):
            if m.path == request.model or request.model in m.path:
                model_entry = m.model_dump()
                break
    
    if not model_entry:
        # Create synthetic model entry
        model_entry = {
            "path": request.model,
            "format": "gguf" if request.model.endswith(".gguf") else "safetensors",
            "model_family": "llama",  # Default guess
            "param_count_b": 7,  # Default guess
        }
    
    # Initialize agents
    quant_agent = QuantAgent(profile)
    kernel_agent = KernelAgent(profile)
    runtime_agent = RuntimeAgent(profile)
    speculative_agent = SpeculativeAgent(profile)
    mem_agent = MemAgent(profile)
    learn_agent = get_learn_agent()
    
    # Get memory patterns
    memory_patterns = {}  # Would query from learn_agent in production
    
    # Select quantization
    from src.models import ModelEntry, ModelFormat, QuantLevel
    
    model_obj = ModelEntry(
        path=model_entry.get("path", request.model),
        sha256="unknown",
        format=ModelFormat(model_entry.get("format", "gguf")),
        size_gb=model_entry.get("size_gb", 5),
        model_family=model_entry.get("model_family"),
        param_count_b=model_entry.get("param_count_b"),
        quant_level=QuantLevel(model_entry.get("quant_level", "Q4_K_M")) if model_entry.get("quant_level") else None
    )
    
    quant_selection = quant_agent.select_quantization(
        model=model_obj,
        context_target=request.context,
        batch_size=request.batch_size,
        workload=request.workload,
        memory_patterns=memory_patterns
    )
    
    # Select kernel
    kernel_selection = kernel_agent.select_kernel(
        model_family=model_obj.model_family,
        param_count_b=model_obj.param_count_b or 7,
        context_len=request.context,
        vram_headroom_gb=quant_selection.vram_headroom_gb,
        memory_patterns=memory_patterns
    )
    
    # Select runtime
    runtime_selection = runtime_agent.select_runtime(
        model_path=request.model,
        model_format=model_obj.format,
        param_count_b=model_obj.param_count_b or 7,
        quant_level=quant_selection.quant_level,
        workload=request.workload,
        batch_size=request.batch_size,
        context_len=request.context,
        vram_headroom_gb=quant_selection.vram_headroom_gb,
        attention_kernel=kernel_selection.attention_kernel,
        memory_patterns=memory_patterns
    )
    
    # Evaluate speculative decoding
    speculative_viability = speculative_agent.evaluate_speculative_decoding(
        target_model=model_obj,
        vram_headroom_gb=quant_selection.vram_headroom_gb,
        batch_size=request.batch_size,
        memory_patterns=memory_patterns
    )
    
    # Compute VRAM budget
    vram_budget = VRAMBudget.compute(
        total_vram_gb=profile.gpu_info.memory_total_gb if profile.gpu_info else 24,
        param_count_b=model_obj.param_count_b or 7,
        bytes_per_param=quant_selection.bytes_per_param,
        num_layers=48,  # Estimated
        num_heads=56,  # Estimated
        head_dim=128,
        context_len=request.context,
        batch_size=request.batch_size
    )
    
    # Get throughput prediction from learn_agent
    prediction = learn_agent.meta_learner.predict_throughput(
        gpu_name=profile.gpu_info.name if profile.gpu_info else "RTX 4090",
        vram_gb=profile.gpu_info.memory_total_gb if profile.gpu_info else 24,
        model_family=model_obj.model_family or "llama",
        param_count_b=model_obj.param_count_b or 7,
        quant_level=quant_selection.quant_level,
        backend=runtime_selection.backend.value,
        kernel=kernel_selection.attention_kernel.value,
        context_len=request.context
    )
    
    # Store optimization run
    run_id = hashlib.sha256(
        f"{request.model}:{request.context}:{request.workload}:{datetime.now().isoformat()}".encode()
    ).hexdigest()[:16]
    
    _optimization_runs[run_id] = {
        "request": request.model_dump(),
        "quant_selection": quant_selection.model_dump(),
        "kernel_selection": kernel_selection.model_dump(),
        "runtime_selection": runtime_selection.model_dump(),
        "speculative": speculative_viability.model_dump() if speculative_viability else None,
        "vram_budget": vram_budget.model_dump(),
        "created_at": datetime.now().isoformat()
    }
    
    return OptimizeResponse(
        quant_selection=quant_selection,
        kernel_selection=kernel_selection,
        runtime_selection=runtime_selection,
        speculative=speculative_viability,
        vram_budget=vram_budget,
        estimated_tps=prediction["predicted_decode_tps"],
        confidence=prediction["confidence"]
    )


@app.get("/api/runtime/{run_id}/cycle")
def get_optimization_cycle(run_id: str):
    """Get optimization run details."""
    if run_id not in _optimization_runs:
        raise HTTPException(status_code=404, detail="Run not found")
    
    return _optimization_runs[run_id]


@app.get("/api/runtime/{run_id}/benchmark")
def get_benchmark_results(run_id: str):
    """Get benchmark results for optimization run."""
    if run_id not in _optimization_runs:
        raise HTTPException(status_code=404, detail="Run not found")
    
    run = _optimization_runs[run_id]
    
    # In production, would run actual benchmark
    bench_agent = get_bench_agent()
    
    return {
        "run_id": run_id,
        "status": "pending",  # Would be updated by background task
        "config": run["runtime_selection"]
    }


@app.get("/api/runtime/{run_id}/config")
def get_recommended_config(run_id: str):
    """Get final recommended configuration for optimization run."""
    if run_id not in _optimization_runs:
        raise HTTPException(status_code=404, detail="Run not found")
    
    run = _optimization_runs[run_id]
    
    return {
        "run_id": run_id,
        "quant": run["quant_selection"],
        "kernel": run["kernel_selection"],
        "runtime": run["runtime_selection"],
        "speculative": run.get("speculative"),
        "vram_budget": run["vram_budget"]
    }


@app.get("/api/runtime/{run_id}/vram-budget")
def get_vram_budget(run_id: str):
    """Get VRAM budget breakdown for optimization run."""
    if run_id not in _optimization_runs:
        raise HTTPException(status_code=404, detail="Run not found")
    
    run = _optimization_runs[run_id]
    return run["vram_budget"]


# ============== Quantization Endpoints ==============

@app.post("/api/quantize")
def quantize_model(
    model_path: str,
    target_quant: str,
    output_path: Optional[str] = None
):
    """
    Start quantization job.
    
    Args:
        model_path: Path to source model
        target_quant: Target quantization level (Q4_K_M, Q8_0, etc.)
        output_path: Optional output path
    
    Returns:
        Job ID for tracking progress.
    """
    from src.quant.llamacpp_quantizer import LlamaCppQuantizer, create_quantizer
    
    if not output_path:
        base_name = os.path.basename(model_path)
        name, ext = os.path.splitext(base_name)
        output_path = f"./models/{name}-{target_quant}{ext}"
    
    config = {
        "input_path": model_path,
        "output_path": output_path,
        "quant_type": target_quant
    }
    
    # Determine quantizer type
    if model_path.endswith(".gguf"):
        quantizer = LlamaCppQuantizer(config)
    else:
        raise HTTPException(
            status_code=400,
            detail="Only GGUF quantization supported directly. Use AutoAWQ/AutoGPTQ for HF models."
        )
    
    # Run quantization (synchronous for now)
    result = quantizer.quantize()
    
    job_id = hashlib.sha256(
        f"{model_path}:{target_quant}:{datetime.now().isoformat()}".encode()
    ).hexdigest()[:16]
    
    # Store job
    _optimization_runs[f"quant_{job_id}"] = {
        "type": "quantization",
        "config": config,
        "result": result,
        "created_at": datetime.now().isoformat()
    }
    
    return {
        "job_id": f"quant_{job_id}",
        "status": "completed" if result.get("success") else "failed",
        "result": result
    }


@app.get("/api/quantize/{job_id}/status")
def get_quantize_status(job_id: str):
    """Get quantization job status."""
    full_id = f"quant_{job_id}" if not job_id.startswith("quant_") else job_id
    
    if full_id not in _optimization_runs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = _optimization_runs[full_id]
    
    return {
        "job_id": job_id,
        "status": "completed" if job.get("result", {}).get("success") else "failed",
        "result": job.get("result", {})
    }


# ============== Speculative Decoding Endpoints ==============

@app.post("/api/speculative/evaluate")
def evaluate_speculative(
    target_model: str,
    draft_model: str,
    context_len: int = 8192
):
    """
    Evaluate speculative decoding viability.
    
    Args:
        target_model: Path to target model
        draft_model: Path to draft model
        context_len: Context length
    
    Returns:
        Viability assessment with expected speedup.
    """
    profile = get_system_profile()
    speculative_agent = SpeculativeAgent(profile)
    
    # Find models in catalog
    target_entry = None
    draft_entry = None
    
    for m in (profile.models or []):
        if isinstance(m, dict):
            if target_model in m.get("path", ""):
                target_entry = m
            if draft_model in m.get("path", ""):
                draft_entry = m
    
    if not target_entry:
        raise HTTPException(status_code=404, detail="Target model not found")
    
    if not draft_entry:
        raise HTTPException(status_code=404, detail="Draft model not found")
    
    from src.models import ModelEntry, ModelFormat
    
    target_obj = ModelEntry(
        path=target_entry.get("path"),
        sha256=target_entry.get("sha256", "unknown"),
        format=ModelFormat(target_entry.get("format", "gguf")),
        size_gb=target_entry.get("size_gb", 5),
        model_family=target_entry.get("model_family"),
        param_count_b=target_entry.get("param_count_b")
    )
    
    # Estimate VRAM headroom
    vram_headroom = (profile.gpu_info.memory_free_gb if profile.gpu_info else 24) - 5
    
    viability = speculative_agent.evaluate_speculative_decoding(
        target_model=target_obj,
        vram_headroom_gb=vram_headroom,
        batch_size=1
    )
    
    if viability:
        return viability.model_dump()
    else:
        return {
            "viable": False,
            "reason": "Insufficient VRAM headroom or poor acceptance rate estimated"
        }


# ============== Estimation Endpoints ==============

@app.get("/api/estimate", response_model=EstimateResponse)
def estimate_performance(request: EstimateRequest):
    """
    Estimate performance for given model/quant/context.
    
    Args:
        model: Model path or identifier
        quant: Quantization level
        context: Context length
    
    Returns:
        Predicted throughput and VRAM requirements.
    """
    profile = get_system_profile()
    learn_agent = get_learn_agent()
    
    # Parse model family from path
    model_lower = request.model.lower()
    if "llama" in model_lower:
        model_family = "llama"
    elif "mistral" in model_lower:
        model_family = "mistral"
    elif "qwen" in model_lower:
        model_family = "qwen"
    elif "gemma" in model_lower:
        model_family = "gemma"
    else:
        model_family = "unknown"
    
    # Estimate param count from quant and typical sizes
    param_estimates = {
        "70B": 70, "72B": 72, "34B": 34, "13B": 13, "8B": 8, "7B": 7, "3B": 3
    }
    param_count_b = 7  # Default
    
    for size, params in param_estimates.items():
        if size.lower() in model_lower:
            param_count_b = params
            break
    
    # Get prediction
    prediction = learn_agent.meta_learner.predict_throughput(
        gpu_name=profile.gpu_info.name if profile.gpu_info else "RTX 4090",
        vram_gb=profile.gpu_info.memory_total_gb if profile.gpu_info else 24,
        model_family=model_family,
        param_count_b=param_count_b,
        quant_level=request.quant,
        backend="exllamav2",
        kernel="flash_attn_2",
        context_len=request.context
    )
    
    # Estimate VRAM
    bytes_per_param = {
        "FP16": 2.0, "Q8_0": 1.05, "Q6_K": 0.75, "Q5_K_M": 0.68,
        "Q4_K_M": 0.55, "Q4_K_S": 0.53, "Q3_K_M": 0.44
    }.get(request.quant, 0.55)
    
    vram_required = param_count_b * bytes_per_param + 2  # Model + KV cache overhead
    
    fits = vram_required <= (profile.gpu_info.memory_total_gb if profile.gpu_info else 24)
    
    return EstimateResponse(
        predicted_tps=prediction["predicted_decode_tps"],
        vram_required_gb=round(vram_required, 1),
        fits=fits,
        confidence=prediction["confidence"]
    )


# ============== Memory/Learning Endpoints ==============

@app.get("/api/memory/configs")
def get_memory_configs():
    """Get config performance library."""
    learn_agent = get_learn_agent()
    return learn_agent.config_store.get_stats()


@app.get("/api/memory/models")
def get_memory_models():
    """Get model architecture graph."""
    learn_agent = get_learn_agent()
    return learn_agent.model_graph.get_stats()


@app.get("/api/memory/quants")
def get_memory_quants():
    """Get quantization outcome library."""
    learn_agent = get_learn_agent()
    return learn_agent.quant_lib.get_stats()


@app.get("/api/memory/meta")
def get_memory_meta():
    """Get meta-learning index."""
    learn_agent = get_learn_agent()
    return learn_agent.meta_learner.get_stats()


@app.get("/api/memory/recommend")
def get_memory_recommendation(
    gpu: str = "RTX 4090",
    model_family: str = "llama",
    param_count_b: float = 7,
    context_len: int = 8192
):
    """Get configuration recommendation from memory."""
    learn_agent = get_learn_agent()
    
    profile = get_system_profile()
    vram_gb = profile.gpu_info.memory_total_gb if profile.gpu_info else 24
    
    rec = learn_agent.get_recommendation(
        gpu_name=gpu,
        vram_gb=vram_gb,
        model_family=model_family,
        param_count_b=param_count_b,
        context_len=context_len
    )
    
    return rec


# ============== Kernel Probe Endpoints ==============

@app.get("/api/kernels/probe")
def probe_kernels():
    """Probe all available attention kernels."""
    config = {
        "batch_size": 1,
        "seq_len": 4096,
        "num_heads": 32,
        "head_dim": 128,
        "num_runs": 10
    }
    
    results = probe_all_kernels(config)
    return results


# ============== Background Tasks ==============

async def run_benchmark_background(run_id: str, config: Dict[str, Any]):
    """Run benchmark in background."""
    bench_agent = get_bench_agent()
    
    # Run benchmark
    result = bench_agent.run_benchmark(
        model_path=config.get("model_path", ""),
        backend=config.get("backend", "exllamav2"),
        quant_level=config.get("quant_level", "Q4_K_M"),
        param_count_b=config.get("param_count_b", 7)
    )
    
    # Run validation cycle
    cycle = bench_agent.run_validation_cycle(
        result,
        config
    )
    
    # Update run
    if run_id in _optimization_runs:
        _optimization_runs[run_id]["benchmark_result"] = result.model_dump()
        _optimization_runs[run_id]["validation_cycle"] = {
            "cycle_number": cycle.cycle_number,
            "all_passed": cycle.all_passed,
            "stages": [s.model_dump() for s in cycle.stages]
        }
    
    # Learn from result
    learn_agent = get_learn_agent()
    profile = get_system_profile()
    
    learn_agent.learn_from_benchmark(
        benchmark_result=result.model_dump(),
        config=config,
        gpu_info=profile.gpu_info.model_dump() if profile.gpu_info else {}
    )


# ============== Startup ==============

@app.on_event("startup")
async def startup_event():
    """Initialize system on startup."""
    global _system_profile, _learn_agent, _bench_agent

    print("Jarvis starting up...")
    
    # Initialize learn agent (doesn't require hardware)
    _learn_agent = LearnAgent()
    
    print("Learn agent initialized")
    
    # System profile will be built lazily on first request
    # This prevents startup from hanging on hardware scans
    _system_profile = None
    
    print("Jarvis API ready. Hardware scan will run on first request.")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
