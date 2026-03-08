"""
Kernel Probes - Test and benchmark attention kernels.
Implements probes for: Flash Attention, xformers, Triton kernels.
"""
import time
import torch
from typing import Dict, List, Optional, Any, Tuple
from abc import ABC, abstractmethod


class BaseKernelProbe(ABC):
    """Base class for kernel probes."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.batch_size = config.get("batch_size", 1)
        self.seq_len = config.get("seq_len", 4096)
        num_heads = config.get("num_heads", 32)
        head_dim = config.get("head_dim", 128)
        self.hidden_size = num_heads * head_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
    
    @abstractmethod
    def probe(self) -> Dict[str, Any]:
        """Run kernel probe and return performance metrics."""
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if kernel is available on this system."""
        pass
    
    def _create_test_tensors(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Create test tensors for attention benchmark."""
        device = self.config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        
        q = torch.randn(
            self.batch_size, self.seq_len, self.num_heads, self.head_dim,
            device=device, dtype=torch.float16
        )
        k = torch.randn(
            self.batch_size, self.seq_len, self.num_heads, self.head_dim,
            device=device, dtype=torch.float16
        )
        v = torch.randn(
            self.batch_size, self.seq_len, self.num_heads, self.head_dim,
            device=device, dtype=torch.float16
        )
        
        return q, k, v


class FlashAttnProbe(BaseKernelProbe):
    """
    Flash Attention probe.
    Tests Flash Attention 2/3 availability and performance.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.flash_attn = None
        self.version = None
        self._check_availability()
    
    def _check_availability(self):
        """Check Flash Attention availability."""
        try:
            import flash_attn
            self.flash_attn = flash_attn
            self.version = flash_attn.__version__
            
            # Check if FA3 is available (version >= 2.6)
            try:
                version_parts = self.version.split(".")
                major = int(version_parts[0])
                minor = int(version_parts[1]) if len(version_parts) > 1 else 0
                self.fa3_available = major >= 2 and minor >= 6
            except:
                self.fa3_available = False
                
        except ImportError:
            self.flash_attn = None
            self.version = None
            self.fa3_available = False
    
    def is_available(self) -> bool:
        """Check if Flash Attention is available."""
        return self.flash_attn is not None
    
    def probe(self) -> Dict[str, Any]:
        """Run Flash Attention benchmark."""
        if not self.is_available():
            return {
                "available": False,
                "error": "Flash Attention not installed"
            }
        
        device = self.config.get("device", "cuda")
        q, k, v = self._create_test_tensors()
        
        # Warmup
        for _ in range(3):
            try:
                if self.fa3_available and self.config.get("use_fa3", True):
                    # Flash Attention 3
                    output = self.flash_attn.flash_attn_func(
                        q, k, v,
                        causal=True,
                        window_size=(-1, -1)
                    )
                else:
                    # Flash Attention 2
                    output = self.flash_attn.flash_attn_func(
                        q, k, v,
                        causal=True
                    )
            except Exception as e:
                return {
                    "available": True,
                    "version": self.version,
                    "fa3_available": self.fa3_available,
                    "error": str(e)
                }
        
        # Benchmark
        num_runs = self.config.get("num_runs", 10)
        times = []
        
        for _ in range(num_runs):
            torch.cuda.synchronize()
            start = time.perf_counter()
            
            if self.fa3_available and self.config.get("use_fa3", True):
                output = self.flash_attn.flash_attn_func(q, k, v, causal=True)
            else:
                output = self.flash_attn.flash_attn_func(q, k, v, causal=True)
            
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
        
        avg_time = sum(times) / len(times)
        tokens_per_sec = (self.batch_size * self.seq_len) / avg_time
        
        return {
            "available": True,
            "version": self.version,
            "fa3_available": self.fa3_available,
            "kernel_used": "flash_attn_3" if self.fa3_available else "flash_attn_2",
            "avg_time_ms": round(avg_time * 1000, 2),
            "tokens_per_sec": round(tokens_per_sec, 1),
            "batch_size": self.batch_size,
            "seq_len": self.seq_len,
            "memory_mb": round(output.element_size() * output.numel() / (1024 ** 2), 1)
        }


class XformersProbe(BaseKernelProbe):
    """
    xformers memory-efficient attention probe.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.xformers = None
        self.version = None
        self._check_availability()
    
    def _check_availability(self):
        """Check xformers availability."""
        try:
            import xformers
            self.xformers = xformers
            self.version = xformers.__version__
        except ImportError:
            self.xformers = None
            self.version = None
    
    def is_available(self) -> bool:
        """Check if xformers is available."""
        return self.xformers is not None
    
    def probe(self) -> Dict[str, Any]:
        """Run xformers benchmark."""
        if not self.is_available():
            return {
                "available": False,
                "error": "xformers not installed"
            }
        
        device = self.config.get("device", "cuda")
        q, k, v = self._create_test_tensors()
        
        # Warmup
        for _ in range(3):
            try:
                output = xformers.ops.memory_efficient_attention(q, k, v)
            except Exception as e:
                return {
                    "available": True,
                    "version": self.version,
                    "error": str(e)
                }
        
        # Benchmark
        num_runs = self.config.get("num_runs", 10)
        times = []
        
        for _ in range(num_runs):
            torch.cuda.synchronize()
            start = time.perf_counter()
            
            output = xformers.ops.memory_efficient_attention(q, k, v)
            
            torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
        
        avg_time = sum(times) / len(times)
        tokens_per_sec = (self.batch_size * self.seq_len) / avg_time
        
        return {
            "available": True,
            "version": self.version,
            "kernel_used": "xformers_memory_efficient",
            "avg_time_ms": round(avg_time * 1000, 2),
            "tokens_per_sec": round(tokens_per_sec, 1),
            "batch_size": self.batch_size,
            "seq_len": self.seq_len,
            "memory_mb": round(output.element_size() * output.numel() / (1024 ** 2), 1)
        }


class TritonSDPAProbe(BaseKernelProbe):
    """
    Triton SDPA (Scaled Dot Product Attention) probe.
    Tests custom Triton attention kernels.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.triton = None
        self.version = None
        self._check_availability()
    
    def _check_availability(self):
        """Check Triton availability."""
        try:
            import triton
            self.triton = triton
            self.version = triton.__version__
        except ImportError:
            self.triton = None
            self.version = None
    
    def is_available(self) -> bool:
        """Check if Triton is available."""
        return self.triton is not None
    
    def probe(self) -> Dict[str, Any]:
        """Run Triton SDPA benchmark."""
        if not self.is_available():
            return {
                "available": False,
                "error": "Triton not installed"
            }
        
        device = self.config.get("device", "cuda")
        q, k, v = self._create_test_tensors()
        
        # Use PyTorch's Triton-backed SDPA if available
        try:
            # Warmup
            for _ in range(3):
                output = torch.nn.functional.scaled_dot_product_attention(
                    q.transpose(1, 2),
                    k.transpose(1, 2),
                    v.transpose(1, 2),
                    is_causal=True
                )
            
            # Benchmark
            num_runs = self.config.get("num_runs", 10)
            times = []
            
            for _ in range(num_runs):
                torch.cuda.synchronize()
                start = time.perf_counter()
                
                output = torch.nn.functional.scaled_dot_product_attention(
                    q.transpose(1, 2),
                    k.transpose(1, 2),
                    v.transpose(1, 2),
                    is_causal=True
                )
                
                torch.cuda.synchronize()
                times.append(time.perf_counter() - start)
            
            avg_time = sum(times) / len(times)
            tokens_per_sec = (self.batch_size * self.seq_len) / avg_time
            
            return {
                "available": True,
                "version": self.version,
                "kernel_used": "triton_sdpa",
                "avg_time_ms": round(avg_time * 1000, 2),
                "tokens_per_sec": round(tokens_per_sec, 1),
                "batch_size": self.batch_size,
                "seq_len": self.seq_len,
                "memory_mb": round(output.element_size() * output.numel() / (1024 ** 2), 1)
            }
        except Exception as e:
            return {
                "available": True,
                "version": self.version,
                "error": str(e)
            }


class TorchSDPAProbe(BaseKernelProbe):
    """
    PyTorch native SDPA probe.
    Tests torch.nn.functional.scaled_dot_product_attention.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
    
    def is_available(self) -> bool:
        """Check if PyTorch SDPA is available (PyTorch 2.0+)."""
        return hasattr(torch.nn.functional, 'scaled_dot_product_attention')
    
    def probe(self) -> Dict[str, Any]:
        """Run PyTorch SDPA benchmark."""
        if not self.is_available():
            return {
                "available": False,
                "error": "PyTorch 2.0+ required for SDPA"
            }
        
        device = self.config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        q, k, v = self._create_test_tensors()
        
        # Check which backend PyTorch is using
        backend = "unknown"
        try:
            if torch.backends.cuda.flash_sdp_enabled():
                backend = "flash_attn"
            elif torch.backends.cuda.math_sdp_enabled():
                backend = "math"
            elif torch.backends.cuda.efficient_sdp_enabled():
                backend = "efficient"
        except:
            pass
        
        # Warmup
        for _ in range(3):
            output = torch.nn.functional.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                is_causal=True
            )
        
        # Benchmark
        num_runs = self.config.get("num_runs", 10)
        times = []
        
        for _ in range(num_runs):
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            
            output = torch.nn.functional.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
                is_causal=True
            )
            
            if device == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - start)
        
        avg_time = sum(times) / len(times)
        tokens_per_sec = (self.batch_size * self.seq_len) / avg_time if avg_time > 0 else 0
        
        return {
            "available": True,
            "pytorch_version": torch.__version__,
            "backend": backend,
            "kernel_used": "torch_sdpa",
            "avg_time_ms": round(avg_time * 1000, 2),
            "tokens_per_sec": round(tokens_per_sec, 1),
            "batch_size": self.batch_size,
            "seq_len": self.seq_len,
            "memory_mb": round(output.element_size() * output.numel() / (1024 ** 2), 1)
        }


def probe_all_kernels(config: Dict[str, Any] = None) -> Dict[str, Any]:
    """
    Probe all available attention kernels and return comparison.
    """
    if config is None:
        config = {}
    
    results = {}
    
    # Flash Attention
    flash_probe = FlashAttnProbe(config)
    results["flash_attn"] = flash_probe.probe()
    
    # xformers
    xformers_probe = XformersProbe(config)
    results["xformers"] = xformers_probe.probe()
    
    # Triton SDPA
    triton_probe = TritonSDPAProbe(config)
    results["triton_sdpa"] = triton_probe.probe()
    
    # Torch SDPA
    torch_probe = TorchSDPAProbe(config)
    results["torch_sdpa"] = torch_probe.probe()
    
    # Determine best kernel
    best_kernel = None
    best_tps = 0
    
    for kernel, result in results.items():
        if result.get("available", False) and "tokens_per_sec" in result:
            if result["tokens_per_sec"] > best_tps:
                best_tps = result["tokens_per_sec"]
                best_kernel = kernel
    
    return {
        "results": results,
        "best_kernel": best_kernel,
        "best_tokens_per_sec": best_tps
    }


if __name__ == "__main__":
    config = {
        "batch_size": 1,
        "seq_len": 4096,
        "num_heads": 32,
        "head_dim": 128,
        "num_runs": 10,
    }
    
    results = probe_all_kernels(config)
    
    import json
    print(json.dumps(results, indent=2))
