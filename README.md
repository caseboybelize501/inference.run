# Autonomous GPU Inference Runtime Jarvis
## Target Hardware
- GPU: 32GB VRAM (RTX 3090 / 4090 / 4090 Ti / PRO W7900 / RTX 5090 / RX 7900 XTX)
- RAM: 128GB system (DDR4-3600+ or DDR5-6400+)
- Storage: NVMe SSD (PCIe 4.0+ recommended for fast model loads)
## Prerequisites
- Python ≥ 3.11 | Node ≥ 20 | Docker + Compose
- CUDA ≥ 12.1 (or ROCm ≥ 5.7 for AMD)
- pip install torch vllm exllamav2 flash-attn triton
- pip install auto-awq auto-gptq pynvml gputil psutil
- llama.cpp: build with CUDA: cmake -DLLAMA_CUDA=ON
- Optional: TensorRT-LLM (compute cap ≥ 8.9 only)
## Quickstart
1. Place model files in ./models/ (GGUF / safetensors / EXL2)
2. docker-compose up -d
3. python src/bootstrap/gpu_scanner.py → verify InferenceProfile
4. POST /api/runtime/optimize { "model": "models/llama3-70B.gguf", "context": 8192, "workload": "single_user" }
## What It Does Automatically
- Selects optimal quantization for your VRAM budget
- Selects best available attention kernel
- Selects inference backend for your workload type
- Benchmarks and validates 7 consecutive passing cycles
- Learns and remembers every config it tests
## Quick Performance Estimate (before running)
GET /api/estimate { model, quant, context } → { predicted_tps, vram_required_gb, fits: bool, confidence }
## Profile Validation
GET /health → { gpu_detected, vram_free_gb, runtimes_available, consecutive_passes, memory_hit_rate }
## Interpreting Results
- decode_tps: raw generation speed (higher = better)
- prefill_tps: prompt processing speed (affects TTFT)
- efficiency: tokens/watt (useful for 24/7 workloads)
- memory_bw_util: % of GPU memory bandwidth used during decode
  → < 50%: you are compute-bound, bigger batch will help
  → > 85%: you are memory-bound, quant down or reduce batch
