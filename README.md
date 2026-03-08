# Autonomous GPU Inference Runtime Jarvis

A self-optimizing inference runtime system that autonomously detects your GPU hardware, selects optimal quantization, kernel, and backend configurations, benchmarks with a 10-stage validation cycle, and builds a cumulative knowledge base of which configurations achieve peak throughput.

## Target Hardware

- **GPU**: 32GB VRAM (RTX 3090 / 4090 / 4090 Ti / PRO W7900 / RTX 5090 / RX 7900 XTX)
- **RAM**: 128GB system (DDR4-3600+ or DDR5-6400+)
- **Storage**: NVMe SSD (PCIe 4.0+ recommended for fast model loads)

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Place Model Files

Put your model files in `./models/`:
- GGUF format (llama.cpp)
- safetensors (vLLM, TensorRT-LLM)
- EXL2 format (ExLlamaV2)

### 3. Run the System

```bash
# Start the API server
python -m uvicorn src.main:app --host 0.0.0.0 --port 8000

# Or use Docker
docker-compose up -d
```

### 4. Access the Dashboard

- API: http://localhost:8000
- Health: http://localhost:8000/health
- Frontend: Build with `npm install && npm run build` in frontend directory

## What It Does Automatically

| Feature | Description |
|---------|-------------|
| **Hardware Detection** | 7-phase bootstrap scanning GPU, RAM, NVMe, CUDA, runtimes, models |
| **Quantization Selection** | VRAM-budget-aware selection with coherence risk checking |
| **Kernel Selection** | Flash Attention 2/3, xformers, Triton SDPA decision tree |
| **Runtime Selection** | vLLM, ExLlamaV2, llama.cpp, TensorRT-LLM backend matrix |
| **Speculative Decoding** | Draft model viability evaluation with speedup estimation |
| **KV Cache Optimization** | FP16/FP8/INT8 dtype, PagedAttention block size, chunked prefill |
| **10-Stage Validation** | 7 consecutive passing cycles for STABLE status |
| **4-Layer Memory** | Cumulative learning from all benchmark runs |

## API Endpoints

### Health & Profile

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | System health check |
| `/api/system/profile` | GET | Complete hardware profile |
| `/api/gpu/status` | GET | Live GPU status |
| `/api/models/catalog` | GET | Model catalog |

### Optimization

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/runtime/optimize` | POST | Get optimal configuration |
| `/api/runtime/{id}/cycle` | GET | Get optimization run details |
| `/api/runtime/{id}/benchmark` | GET | Get benchmark results |
| `/api/runtime/{id}/config` | GET | Get recommended config |
| `/api/runtime/{id}/vram-budget` | GET | Get VRAM budget breakdown |

### Quantization

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/quantize` | POST | Start quantization job |
| `/api/quantize/{id}/status` | GET | Get quantization status |

### Speculative Decoding

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/speculative/evaluate` | POST | Evaluate draft model viability |

### Estimation

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/estimate` | GET | Predict throughput for config |

### Memory/Learning

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/memory/configs` | GET | Config performance stats |
| `/api/memory/models` | GET | Model graph stats |
| `/api/memory/quants` | GET | Quantization outcome stats |
| `/api/memory/meta` | GET | Meta-learning stats |
| `/api/memory/recommend` | GET | Get configuration recommendation |

### Kernel Probing

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/kernels/probe` | GET | Probe all attention kernels |

## Architecture

### Bootstrap Phases (7-Phase Hardware Scan)

```
Phase 1: GPU Identity & Memory (nvidia-smi / rocm-smi)
Phase 2: System RAM & CPU (psutil, dmidecode)
Phase 3: NVMe Storage Speed (nvme list, fio)
Phase 4: CUDA/ROCm Toolkit (nvcc, PyTorch)
Phase 5: Runtime Inventory (llama.cpp, vLLM, ExLlamaV2, etc.)
Phase 6: Model Workspace (SHA256 dedup, metadata extraction)
Phase 7: Server Probe (ollama, vLLM, tabbyAPI ports)
```

### Agents

| Agent | Responsibility |
|-------|---------------|
| **QuantAgent** | VRAM budget computation, quantization selection matrix |
| **KernelAgent** | FlashAttn 2/3, xformers, Triton decision tree |
| **RuntimeAgent** | Backend selection (vLLM, ExLlamaV2, llama.cpp, etc.) |
| **SpeculativeAgent** | Draft model viability, acceptance rate estimation |
| **MemAgent** | KV cache dtype, PagedAttention, chunked prefill |
| **BenchAgent** | 10-stage validation cycle, benchmark harness |
| **LearnAgent** | 4-layer memory system |

### 4-Layer Memory Architecture

```
Layer 1: Config Performance Store
  - Stores benchmark results indexed by hardware, model, configuration
  - Query: "best config for Llama-3-70B on RTX 4090 at 8k context"

Layer 2: Model Architecture Graph
  - Neo4j-style graph of model→backend→kernel→outcome relationships
  - Query: "peak throughput backend for 70B MoE at 32k context"

Layer 3: Quantization Outcome Library
  - PPL deltas, coherence issues, VRAM savings per quantization
  - Seeded knowledge: "Llama-3 70B below Q3_K_S: coherence failure"

Layer 4: Meta-Learning Index
  - sklearn-based throughput prediction
  - Seeded baselines: "RTX 4090 + Llama-3-8B Q8_0 → ~120 tok/s"
```

### 10-Stage Validation Cycle

| Stage | Name | Criteria |
|-------|------|----------|
| 1 | VRAM Fit | Model loads, headroom ≥ 1.5GB |
| 2 | Correctness | PPL delta vs FP16 ≤ 5% |
| 3 | Prefill Throughput | tok/s ≥ memory floor |
| 4 | Decode Throughput BS=1 | tok/s ≥ memory floor |
| 5 | Batched Decode | BS=4/8 scaling ≥ 70% |
| 6 | TTFT Target | ≤ 500ms at 512-token prompt |
| 7 | Context Scaling | Degradation ≤ 30% at 32k |
| 8 | Sustained Load | ≤ 5% variance over 30min |
| 9 | Memory Bandwidth | BW util ≥ 70% (decode) |
| 10 | Regression | Prior STABLE configs pass |

**STABLE Status**: 7 consecutive passing cycles

## VRAM Budget Model

```
MODEL_VRAM   = param_count_B × bytes_per_param(quant)
KV_VRAM      = 2 × num_layers × num_heads × head_dim × context_len × batch_size × dtype_bytes
OVERHEAD     = 1.5GB (CUDA context + activations + scratch)
HEADROOM     = TOTAL_VRAM - MODEL_VRAM - KV_VRAM - OVERHEAD
REQUIREMENT  = HEADROOM ≥ 1.5GB (hard minimum)
```

### Bytes per Parameter by Quantization

| Quant | Bytes/Param | Quality |
|-------|-------------|---------|
| FP16 | 2.00 | Best |
| Q8_0 | 1.05 | Excellent |
| Q6_K | 0.75 | Very Good |
| Q5_K_M | 0.68 | Good |
| Q4_K_M | 0.55 | Sweet Spot |
| Q4_K_S | 0.53 | Good |
| Q3_K_M | 0.44 | Acceptable |
| EXL2 4bpw | 0.53 | Sweet Spot |
| EXL2 3.5bpw | 0.48 | Good |

## Example Usage

### Get Optimal Configuration

```bash
curl -X POST http://localhost:8000/api/runtime/optimize \
  -H "Content-Type: application/json" \
  -d '{
    "model": "./models/llama3-70b.gguf",
    "context": 8192,
    "workload": "single_user",
    "batch_size": 1
  }'
```

### Get Performance Estimate

```bash
curl "http://localhost:8000/api/estimate?model=llama3-70b&quant=Q4_K_M&context=8192"
```

### Probe Attention Kernels

```bash
curl http://localhost:8000/api/kernels/probe
```

## Prerequisites

- Python ≥ 3.11
- CUDA ≥ 12.1 (or ROCm ≥ 5.7 for AMD)
- Node ≥ 20 (for frontend)
- Docker + Compose (optional)

### Install ML Runtimes

```bash
# Core
pip install torch vllm exllamav2 llama-cpp-python

# Quantization
pip install auto-awq auto-gptq

# Kernels
pip install flash-attn triton xformers

# Monitoring
pip install pynvml psutil httpx
```

### Build llama.cpp with CUDA

```bash
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
cmake -B build -DLLAMA_CUDA=ON
cmake --build build --config Release
```

## Interpreting Results

| Metric | Meaning |
|--------|---------|
| `decode_tps` | Raw generation speed (higher = better) |
| `prefill_tps` | Prompt processing speed (affects TTFT) |
| `efficiency` | Tokens/watt (useful for 24/7 workloads) |
| `memory_bw_util` | % of GPU memory bandwidth used |
| → < 50% | Compute-bound, bigger batch will help |
| → > 85% | Memory-bound, quant down or reduce batch |

## Project Structure

```
inference.run/
├── src/
│   ├── main.py                 # FastAPI application
│   ├── models.py               # Pydantic data models
│   ├── bootstrap/              # Hardware scanning
│   │   ├── gpu_scanner.py
│   │   ├── system_ram_scanner.py
│   │   ├── nvme_scanner.py
│   │   ├── cuda_scanner.py
│   │   ├── runtime_scanner.py
│   │   ├── model_workspace_scanner.py
│   │   ├── server_probe.py
│   │   ├── dedup_registry.py
│   │   └── system_profile.py
│   ├── agents/                 # Decision agents
│   │   ├── quant_agent.py
│   │   ├── kernel_agent.py
│   │   ├── runtime_agent.py
│   │   ├── speculative_agent.py
│   │   ├── mem_agent.py
│   │   ├── bench_agent.py
│   │   └── learn_agent.py
│   ├── runtime/                # Inference runners
│   │   ├── llamacpp_runner.py
│   │   ├── vllm_runner.py
│   │   ├── exllamav2_runner.py
│   │   ├── tabbyapi_runner.py
│   │   ├── tensorrt_runner.py
│   │   └── ollama_runner.py
│   ├── quant/                  # Quantization runners
│   │   ├── llamacpp_quantizer.py
│   │   ├── autoawq_runner.py
│   │   ├── autogptq_runner.py
│   │   └── exl2_converter.py
│   ├── kernel/                 # Kernel probes
│   │   ├── flash_attn_probe.py
│   │   ├── triton_kernels.py
│   │   └── xformers_probe.py
│   └── bench/                  # Benchmark components
│       ├── benchmark_harness.py
│       ├── ppl_evaluator.py
│       ├── vram_monitor.py
│       ├── throughput_analyzer.py
│       └── nsight_runner.py
├── frontend/src/pages/         # React components
│   ├── BenchmarkDashboard.jsx
│   ├── VRAMBudgetVisualizer.jsx
│   ├── ConfigRecommender.jsx
│   ├── ThroughputHistory.jsx
│   └── MemoryDashboard.jsx
├── models/                     # Model files directory
├── data/                       # Persistent memory data
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

## License

MIT

## Acknowledgments

- llama.cpp team for GGUF quantization
- vLLM team for PagedAttention
- ExLlamaV2 team for EXL2 format
- Flash Attention team (Tri Dao et al.)
- AutoAWQ and AutoGPTQ teams
