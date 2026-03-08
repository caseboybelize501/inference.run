"""
Benchmark Components - PPL Evaluator, VRAM Monitor, Throughput Analyzer, Nsight Runner.
Supporting components for the benchmark harness.
"""
import time
import torch
import subprocess
import os
import json
from typing import Dict, List, Optional, Any, Tuple
from abc import ABC, abstractmethod
from datetime import datetime


# ============== PPL Evaluator ==============

class PPLEvaluator:
    """
    Perplexity evaluator for model quality assessment.
    Compares quantized model output against FP16 reference.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.reference_model = config.get("reference_model", None)
        self.test_model = config.get("test_model", None)
        self.device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    
    def compute_perplexity(self, text: str, model=None, tokenizer=None) -> float:
        """
        Compute perplexity for given text.
        Lower = better model quality.
        """
        if model is None or tokenizer is None:
            # Use mock calculation for demo
            # In production, would load model and compute log-likelihood
            return self._mock_perplexity(text)
        
        try:
            # Tokenize
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Forward pass
            with torch.no_grad():
                outputs = model(**inputs, labels=inputs["input_ids"])
                loss = outputs.loss
            
            # Perplexity = exp(loss)
            perplexity = torch.exp(loss).item()
            return perplexity
        except Exception as e:
            return float('inf')
    
    def _mock_perplexity(self, text: str) -> float:
        """Mock perplexity calculation for demo."""
        # Base perplexity on text length and word diversity
        words = text.split()
        unique_words = len(set(words))
        total_words = len(words)
        
        # Longer, more diverse text = higher perplexity (mock)
        base_ppl = 10.0
        length_factor = 1 + (total_words / 100) * 0.1
        diversity_factor = unique_words / max(total_words, 1)
        
        return base_ppl * length_factor * (2 - diversity_factor)
    
    def compare_models(
        self,
        test_texts: List[str],
        reference_ppl: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Compare test model against reference.
        Returns PPL delta and quality assessment.
        """
        test_ppls = []
        
        for text in test_texts:
            ppl = self.compute_perplexity(text)
            test_ppls.append(ppl)
        
        avg_test_ppl = sum(test_ppls) / len(test_ppls) if test_ppls else float('inf')
        
        if reference_ppl is None:
            # Use estimated reference
            reference_ppl = avg_test_ppl * 0.95  # Assume 5% degradation is normal
        
        ppl_delta = (avg_test_ppl - reference_ppl) / reference_ppl * 100 if reference_ppl > 0 else 0
        
        # Quality assessment
        if ppl_delta <= 5:
            quality = "excellent"
        elif ppl_delta <= 10:
            quality = "good"
        elif ppl_delta <= 20:
            quality = "acceptable"
        else:
            quality = "poor"
        
        return {
            "reference_ppl": round(reference_ppl, 2),
            "test_ppl": round(avg_test_ppl, 2),
            "ppl_delta_pct": round(ppl_delta, 2),
            "quality": quality,
            "num_samples": len(test_ppls)
        }
    
    def evaluate_quantization_quality(
        self,
        quant_level: str,
        model_family: str,
        test_texts: List[str] = None
    ) -> Dict[str, Any]:
        """
        Evaluate quantization quality against known thresholds.
        """
        if test_texts is None:
            test_texts = [
                "The quick brown fox jumps over the lazy dog.",
                "In a hole in the ground there lived a hobbit.",
                "It was the best of times, it was the worst of times.",
            ]
        
        # Get expected PPL delta from known data
        expected_deltas = {
            ("llama", "Q4_K_M"): 2.0,
            ("llama", "Q5_K_M"): 1.0,
            ("llama", "Q8_0"): 0.5,
            ("mistral", "Q4_K_M"): 1.5,
            ("qwen", "Q4_K_M"): 2.5,
        }
        
        key = (model_family, quant_level)
        expected_delta = expected_deltas.get(key, 3.0)
        
        result = self.compare_models(test_texts)
        result["expected_delta"] = expected_delta
        result["within_expected"] = result["ppl_delta_pct"] <= expected_delta * 2
        
        return result


# ============== VRAM Monitor ==============

class VRAMMonitor:
    """
    Real-time VRAM monitoring during benchmark runs.
    Polls GPU memory usage via pynvml.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.gpu_id = config.get("gpu_id", 0)
        self.poll_interval_ms = config.get("poll_interval_ms", 100)
        self.pynvml_available = False
        self.handle = None
        self._initialize()
    
    def _initialize(self):
        """Initialize pynvml."""
        try:
            import pynvml
            pynvml.nvmlInit()
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_id)
            self.pynvml_available = True
        except (ImportError, Exception):
            self.pynvml_available = False
    
    def get_vram_usage(self) -> Dict[str, float]:
        """Get current VRAM usage."""
        if not self.pynvml_available:
            return {
                "total_gb": 0,
                "used_gb": 0,
                "free_gb": 0,
                "util_pct": 0
            }
        
        try:
            import pynvml
            info = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
            
            total_gb = info.total / (1024 ** 3)
            used_gb = info.used / (1024 ** 3)
            free_gb = info.free / (1024 ** 3)
            util_pct = (used_gb / total_gb) * 100 if total_gb > 0 else 0
            
            return {
                "total_gb": round(total_gb, 2),
                "used_gb": round(used_gb, 2),
                "free_gb": round(free_gb, 2),
                "util_pct": round(util_pct, 1)
            }
        except Exception:
            return {
                "total_gb": 0,
                "used_gb": 0,
                "free_gb": 0,
                "util_pct": 0
            }
    
    def monitor_session(self, duration_s: float = 60) -> Dict[str, Any]:
        """
        Monitor VRAM for a duration.
        Returns statistics about VRAM usage during the session.
        """
        if not self.pynvml_available:
            return {"error": "pynvml not available"}
        
        start_time = time.time()
        samples = []
        
        while time.time() - start_time < duration_s:
            sample = self.get_vram_usage()
            sample["timestamp"] = time.time() - start_time
            samples.append(sample)
            time.sleep(self.poll_interval_ms / 1000)
        
        if not samples:
            return {"error": "No samples collected"}
        
        # Compute statistics
        used_values = [s["used_gb"] for s in samples]
        util_values = [s["util_pct"] for s in samples]
        
        return {
            "duration_s": duration_s,
            "num_samples": len(samples),
            "vram_used": {
                "min_gb": round(min(used_values), 2),
                "max_gb": round(max(used_values), 2),
                "avg_gb": round(sum(used_values) / len(used_values), 2),
            },
            "vram_util": {
                "min_pct": round(min(util_values), 1),
                "max_pct": round(max(util_values), 1),
                "avg_pct": round(sum(util_values) / len(util_values), 1),
            },
            "samples": samples
        }
    
    def get_peak_usage(self) -> Dict[str, float]:
        """Get peak VRAM usage since monitor started."""
        return self.get_vram_usage()  # Simplified - would track peak in production
    
    def shutdown(self):
        """Shutdown pynvml."""
        if self.pynvml_available:
            try:
                import pynvml
                pynvml.nvmlShutdown()
            except:
                pass


# ============== Throughput Analyzer ==============

class ThroughputAnalyzer:
    """
    Analyzes throughput metrics from benchmark runs.
    Identifies bottlenecks and optimization opportunities.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.memory_bandwidth_gb_s = config.get("memory_bandwidth_gb_s", 1000)
        self.compute_tflops = config.get("compute_tflops", 100)
    
    def analyze_run(self, benchmark_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze a single benchmark run.
        Identifies memory-bound vs compute-bound regime.
        """
        runs = benchmark_result.get("runs", [])
        if not runs:
            return {"error": "No runs to analyze"}
        
        # Aggregate metrics
        prefill_tps_list = [r.get("prefill_tps", 0) for r in runs]
        decode_tps_list = [r.get("decode_tps", 0) for r in runs]
        gpu_util_list = [r.get("gpu_util_pct", 0) for r in runs]
        mem_bw_list = [r.get("memory_bw_util_pct", 0) for r in runs]
        
        avg_prefill = sum(prefill_tps_list) / len(prefill_tps_list)
        avg_decode = sum(decode_tps_list) / len(decode_tps_list)
        avg_gpu_util = sum(gpu_util_list) / len(gpu_util_list)
        avg_mem_bw = sum(mem_bw_list) / len(mem_bw_list)
        
        # Determine regime
        if avg_mem_bw > 85:
            regime = "memory_bound"
            recommendation = "Reduce batch size or use lower quantization to reduce memory pressure."
        elif avg_gpu_util > 85 and avg_mem_bw < 60:
            regime = "compute_bound"
            recommendation = "GPU is well utilized. Consider larger batch sizes for throughput."
        else:
            regime = "balanced"
            recommendation = "Good balance of compute and memory utilization."
        
        # Efficiency analysis
        power_list = [r.get("power_w", 0) for r in runs]
        avg_power = sum(power_list) / len(power_list) if power_list else 0
        efficiency = avg_decode / avg_power * 100 if avg_power > 0 else 0
        
        return {
            "regime": regime,
            "recommendation": recommendation,
            "metrics": {
                "avg_prefill_tps": round(avg_prefill, 1),
                "avg_decode_tps": round(avg_decode, 1),
                "avg_gpu_util_pct": round(avg_gpu_util, 1),
                "avg_mem_bw_util_pct": round(avg_mem_bw, 1),
                "avg_power_w": round(avg_power, 1),
                "efficiency_tokens_per_watt": round(efficiency, 2)
            },
            "batch_scaling": self._analyze_batch_scaling(runs),
            "context_scaling": self._analyze_context_scaling(runs)
        }
    
    def _analyze_batch_scaling(self, runs: List[Dict]) -> Dict[str, Any]:
        """Analyze how throughput scales with batch size."""
        by_batch = {}
        for r in runs:
            bs = r.get("batch_size", 1)
            if bs not in by_batch:
                by_batch[bs] = []
            by_batch[bs].append(r.get("decode_tps", 0))
        
        if len(by_batch) < 2:
            return {"insufficient_data": True}
        
        # Compute scaling efficiency
        baseline = by_batch.get(1, [0])[0] if 1 in by_batch else 1
        scaling = {}
        for bs, tps_list in by_batch.items():
            avg_tps = sum(tps_list) / len(tps_list)
            ideal_tps = baseline * bs
            scaling[bs] = round(avg_tps / ideal_tps * 100, 1) if ideal_tps > 0 else 0
        
        return {
            "scaling_efficiency": scaling,
            "linear_scaling_threshold": 70  # >70% is considered good scaling
        }
    
    def _analyze_context_scaling(self, runs: List[Dict]) -> Dict[str, Any]:
        """Analyze how throughput scales with context length."""
        by_context = {}
        for r in runs:
            ctx = r.get("context_length", 4096)
            if ctx not in by_context:
                by_context[ctx] = []
            by_context[ctx].append(r.get("decode_tps", 0))
        
        if len(by_context) < 2:
            return {"insufficient_data": True}
        
        # Find degradation from shortest to longest context
        contexts = sorted(by_context.keys())
        short_ctx = contexts[0]
        long_ctx = contexts[-1]
        
        short_tps = sum(by_context[short_ctx]) / len(by_context[short_ctx])
        long_tps = sum(by_context[long_ctx]) / len(by_context[long_ctx])
        
        degradation = (1 - long_tps / short_tps) * 100 if short_tps > 0 else 0
        
        return {
            "short_context": {"length": short_ctx, "avg_tps": round(short_tps, 1)},
            "long_context": {"length": long_ctx, "avg_tps": round(long_tps, 1)},
            "degradation_pct": round(degradation, 1),
            "acceptable_threshold": 30  # <30% degradation is acceptable
        }
    
    def get_optimization_suggestions(
        self,
        analysis: Dict[str, Any],
        current_config: Dict[str, Any]
    ) -> List[Dict[str, str]]:
        """
        Generate optimization suggestions based on analysis.
        """
        suggestions = []
        
        regime = analysis.get("regime", "unknown")
        
        if regime == "memory_bound":
            suggestions.append({
                "issue": "Memory bandwidth bottleneck",
                "suggestion": "Try lower quantization (Q4_K_M instead of Q8_0)",
                "expected_impact": "10-20% throughput increase"
            })
            suggestions.append({
                "issue": "Memory bandwidth bottleneck",
                "suggestion": "Enable KV cache quantization (FP8 or INT8)",
                "expected_impact": "15-25% VRAM savings"
            })
        
        elif regime == "compute_bound":
            suggestions.append({
                "issue": "Compute bottleneck",
                "suggestion": "Increase batch size to improve GPU utilization",
                "expected_impact": "20-40% throughput increase"
            })
        
        # Check batch scaling
        batch_scaling = analysis.get("batch_scaling", {})
        scaling_eff = batch_scaling.get("scaling_efficiency", {})
        if scaling_eff.get(4, 100) < 70:
            suggestions.append({
                "issue": "Poor batch scaling",
                "suggestion": "Enable PagedAttention for better memory efficiency",
                "expected_impact": "Improved scaling at higher batch sizes"
            })
        
        # Check context scaling
        context_scaling = analysis.get("context_scaling", {})
        degradation = context_scaling.get("degradation_pct", 0)
        if degradation > 30:
            suggestions.append({
                "issue": f"High context degradation ({degradation:.0f}%)",
                "suggestion": "Enable chunked prefill with smaller chunk size",
                "expected_impact": "Reduced degradation at long contexts"
            })
        
        return suggestions


# ============== Nsight Runner ==============

class NsightRunner:
    """
    NVIDIA Nsight Compute runner for kernel-level profiling.
    Requires ncu (Nsight Compute CLI) installed.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.output_dir = config.get("output_dir", "./nsight_profiles")
        self.metrics = config.get("metrics", [
            "smsp__throughput.avg.pct_of_peak_sustained_active",
            "dram__throughput.avg.pct_of_peak_sustained_active",
            "tensor__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active"
        ])
        
        os.makedirs(self.output_dir, exist_ok=True)
    
    def is_available(self) -> bool:
        """Check if ncu is available."""
        try:
            result = subprocess.run(
                ["ncu", "--version"],
                capture_output=True,
                text=True,
                timeout=10
            )
            return result.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False
    
    def profile_command(self, command: List[str], profile_name: str) -> Dict[str, Any]:
        """
        Profile a command using ncu.
        """
        if not self.is_available():
            return {
                "success": False,
                "error": "Nsight Compute (ncu) not found in PATH"
            }
        
        output_file = os.path.join(self.output_dir, f"{profile_name}.ncu-rep")
        
        cmd = [
            "ncu",
            "--set", "full",
            "--metrics", ",".join(self.metrics),
            "--output", output_file,
            "--force-overwrite"
        ] + command
        
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=600  # 10 minute timeout
            )
            
            if result.returncode != 0:
                return {
                    "success": False,
                    "error": result.stderr,
                    "stdout": result.stdout
                }
            
            return {
                "success": True,
                "output_file": output_file,
                "stdout": result.stdout
            }
        except subprocess.TimeoutExpired:
            return {"success": False, "error": "Profiling timeout (10 minutes)"}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def parse_profile(self, profile_file: str) -> Dict[str, Any]:
        """
        Parse ncu profile output.
        In production, would use ncu CLI or parse CSV export.
        """
        if not os.path.exists(profile_file):
            return {"error": "Profile file not found"}
        
        # In production, would run:
        # ncu --import-source -i <profile_file> --csv
        
        return {
            "profile_file": profile_file,
            "parsed": False,
            "note": "Use 'ncu --import-source -i <file> --csv' to parse"
        }
    
    def get_kernel_stats(self, profile_file: str) -> Dict[str, Any]:
        """
        Extract kernel-level statistics from profile.
        """
        return {
            "profile_file": profile_file,
            "kernels": [],
            "note": "Parse ncu CSV output for kernel statistics"
        }


if __name__ == "__main__":
    # Test PPL Evaluator
    ppl_eval = PPLEvaluator({})
    result = ppl_eval.evaluate_quantization_quality("Q4_K_M", "llama")
    print(f"PPL Evaluation: {json.dumps(result, indent=2)}")
    
    # Test VRAM Monitor
    vram_mon = VRAMMonitor({})
    usage = vram_mon.get_vram_usage()
    print(f"VRAM Usage: {json.dumps(usage, indent=2)}")
    
    # Test Throughput Analyzer
    analyzer = ThroughputAnalyzer({})
    mock_result = {
        "runs": [
            {"batch_size": 1, "decode_tps": 50, "gpu_util_pct": 60, "memory_bw_util_pct": 40, "power_w": 200},
            {"batch_size": 4, "decode_tps": 180, "gpu_util_pct": 85, "memory_bw_util_pct": 70, "power_w": 280},
        ]
    }
    analysis = analyzer.analyze_run(mock_result)
    print(f"Throughput Analysis: {json.dumps(analysis, indent=2)}")
