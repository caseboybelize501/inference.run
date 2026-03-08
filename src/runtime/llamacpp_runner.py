"""
Runtime Runners - Execute inference using various backends.
Implements runners for: llama.cpp, vLLM, ExLlamaV2, tabbyAPI, TensorRT-LLM, Ollama.
"""
import subprocess
import asyncio
import time
import os
from typing import Dict, List, Optional, Any, AsyncIterator
from abc import ABC, abstractmethod


class BaseRunner(ABC):
    """Base class for inference runners."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.model_path = config.get("model_path", "")
        self.context_len = config.get("context_len", 8192)
        self.batch_size = config.get("batch_size", 1)
        self.gpu_layers = config.get("gpu_layers", -1)  # -1 = all
    
    @abstractmethod
    def generate(self, prompt: str, max_tokens: int = 100) -> Dict[str, Any]:
        """Generate text from prompt."""
        pass
    
    @abstractmethod
    async def generate_stream(self, prompt: str, max_tokens: int = 100) -> AsyncIterator[str]:
        """Stream generation tokens."""
        pass
    
    @abstractmethod
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        pass
    
    def measure_throughput(self, prompt: str, generate_tokens: int = 100) -> Dict[str, float]:
        """Measure prefill and decode throughput."""
        # Prefill phase
        prefill_start = time.perf_counter()
        result = self.generate(prompt, max_tokens=1)
        prefill_time = time.perf_counter() - prefill_start
        
        # Decode phase
        decode_start = time.perf_counter()
        result = self.generate(prompt, max_tokens=generate_tokens)
        decode_time = time.perf_counter() - decode_start
        
        prefill_tps = len(prompt.split()) / prefill_time if prefill_time > 0 else 0
        decode_tps = generate_tokens / decode_time if decode_time > 0 else 0
        
        return {
            "prefill_tps": round(prefill_tps, 1),
            "decode_tps": round(decode_tps, 1),
            "prefill_time_s": round(prefill_time, 3),
            "decode_time_s": round(decode_time, 3),
            "total_tokens": generate_tokens
        }


class LlamaCppRunner(BaseRunner):
    """
    llama.cpp runner for GGUF models.
    Supports CUDA, Metal, and CPU backends.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.quantization = config.get("quantization", "Q4_K_M")
        self.threads = config.get("threads", os.cpu_count() or 4)
        self.main_gpu = config.get("main_gpu", 0)
        
        # Build command
        self.cmd = self._build_command()
    
    def _build_command(self) -> List[str]:
        """Build llama-cli command."""
        cmd = [
            "llama-cli",
            "-m", self.model_path,
            "-c", str(self.context_len),
            "-t", str(self.threads),
            "-ngl", str(self.gpu_layers),
            "-b", str(self.batch_size),
        ]
        
        if self.main_gpu >= 0:
            cmd.extend(["--main-gpu", str(self.main_gpu)])
        
        return cmd
    
    def generate(self, prompt: str, max_tokens: int = 100) -> Dict[str, Any]:
        """Generate text using llama-cli."""
        cmd = self.cmd + [
            "-p", prompt,
            "-n", str(max_tokens),
            "--temp", str(self.config.get("temperature", 0.7)),
            "--top-p", str(self.config.get("top_p", 0.9)),
        ]
        
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.config.get("timeout", 300)
            )
            
            output = result.stdout
            generation = output.split(prompt)[-1].strip() if prompt in output else output.strip()
            
            return {
                "success": True,
                "generation": generation,
                "prompt_tokens": len(prompt.split()),
                "generation_tokens": len(generation.split()),
                "backend": "llama_cpp"
            }
        except subprocess.TimeoutExpired:
            return {"success": False, "error": "Generation timeout"}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    async def generate_stream(self, prompt: str, max_tokens: int = 100) -> AsyncIterator[str]:
        """Stream generation using llama-cli."""
        cmd = self.cmd + [
            "-p", prompt,
            "-n", str(max_tokens),
            "--temp", str(self.config.get("temperature", 0.7)),
        ]
        
        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )
        
        async for line in process.stdout:
            yield line.decode().strip()
        
        await process.wait()
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        return {
            "path": self.model_path,
            "format": "GGUF",
            "context_len": self.context_len,
            "batch_size": self.batch_size,
            "gpu_layers": self.gpu_layers,
            "backend": "llama_cpp"
        }


class VLLMRunner(BaseRunner):
    """
    vLLM runner for safetensors/AWQ/GPTQ models.
    Supports PagedAttention and continuous batching.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.tensor_parallel_size = config.get("tensor_parallel_size", 1)
        self.max_num_seqs = config.get("max_num_seqs", 64)
        self.gpu_memory_utilization = config.get("gpu_memory_utilization", 0.9)
        self.kv_cache_dtype = config.get("kv_cache_dtype", "auto")
        
        self.llm = None
        self._initialized = False
    
    def _initialize(self):
        """Initialize vLLM engine."""
        if self._initialized:
            return
        
        try:
            from vllm import LLM, SamplingParams
            
            self.llm = LLM(
                model=self.model_path,
                tensor_parallel_size=self.tensor_parallel_size,
                max_num_seqs=self.max_num_seqs,
                gpu_memory_utilization=self.gpu_memory_utilization,
                kv_cache_dtype=self.kv_cache_dtype,
                max_model_len=self.context_len,
            )
            self._initialized = True
        except ImportError:
            raise RuntimeError("vLLM not installed. Run: pip install vllm")
    
    def generate(self, prompt: str, max_tokens: int = 100) -> Dict[str, Any]:
        """Generate text using vLLM."""
        self._initialize()
        
        from vllm import SamplingParams
        
        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=self.config.get("temperature", 0.7),
            top_p=self.config.get("top_p", 0.9),
        )
        
        outputs = self.llm.generate([prompt], sampling_params)
        
        if outputs:
            output = outputs[0].outputs[0].text
            return {
                "success": True,
                "generation": output,
                "prompt_tokens": len(outputs[0].prompt_token_ids),
                "generation_tokens": len(output.split()),
                "backend": "vllm"
            }
        
        return {"success": False, "error": "No output generated"}
    
    async def generate_stream(self, prompt: str, max_tokens: int = 100) -> AsyncIterator[str]:
        """Stream generation using vLLM."""
        self._initialize()
        
        from vllm import SamplingParams
        
        sampling_params = SamplingParams(
            max_tokens=max_tokens,
            temperature=self.config.get("temperature", 0.7),
            top_p=self.config.get("top_p", 0.9),
        )
        
        # vLLM streaming
        results_generator = self.llm.generate([prompt], sampling_params)
        
        for output in results_generator:
            yield output.outputs[0].text
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        return {
            "path": self.model_path,
            "format": "safetensors/AWQ/GPTQ",
            "context_len": self.context_len,
            "batch_size": self.max_num_seqs,
            "tensor_parallel": self.tensor_parallel_size,
            "kv_cache_dtype": self.kv_cache_dtype,
            "backend": "vllm"
        }


class ExLlamaV2Runner(BaseRunner):
    """
    ExLlamaV2 runner for EXL2 models.
    Optimized for single-GPU high-throughput inference.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.max_seq_len = config.get("max_seq_len", self.context_len)
        self.cache_q4 = config.get("cache_q4", False)
        
        self.model = None
        self.settings = None
        self._initialized = False
    
    def _initialize(self):
        """Initialize ExLlamaV2 model."""
        if self._initialized:
            return
        
        try:
            import torch
            from exllamav2 import (
                ExLlamaV2,
                ExLlamaV2Config,
                ExLlamaV2Cache,
                ExLlamaV2Tokenizer
            )
            from exllamav2.generator import ExLlamaV2DynamicGenerator
            
            config = ExLlamaV2Config()
            config.model_dir = self.model_path
            config.max_seq_len = self.max_seq_len
            config.no_flash_attn = not self.config.get("flash_attn", True)
            
            self.model = ExLlamaV2(config)
            
            cache = ExLlamaV2Cache(self.model, lazy=True, max_seq_len=self.max_seq_len)
            
            self.tokenizer = ExLlamaV2Tokenizer(config)
            self.generator = ExLlamaV2DynamicGenerator(
                model=self.model,
                cache=cache,
                tokenizer=self.tokenizer
            )
            
            self._initialized = True
        except ImportError:
            raise RuntimeError("ExLlamaV2 not installed. Run: pip install exllamav2")
    
    def generate(self, prompt: str, max_tokens: int = 100) -> Dict[str, Any]:
        """Generate text using ExLlamaV2."""
        self._initialize()
        
        import torch
        
        # Tokenize prompt
        ids = self.tokenizer.encode(prompt)
        
        # Generate
        settings = self.generator.settings()
        settings.temperature = self.config.get("temperature", 0.7)
        settings.top_p = self.config.get("top_p", 0.9)
        settings.top_k = self.config.get("top_k", 50)
        
        result = self.generator.generate(
            prompt=None,
            max_new_tokens=max_tokens,
            settings=settings
        )
        
        output = self.tokenizer.decode(result)
        
        return {
            "success": True,
            "generation": output,
            "prompt_tokens": len(ids[0]),
            "generation_tokens": len(output.split()),
            "backend": "exllamav2"
        }
    
    async def generate_stream(self, prompt: str, max_tokens: int = 100) -> AsyncIterator[str]:
        """Stream generation using ExLlamaV2."""
        self._initialize()
        
        # ExLlamaV2 streaming generation
        settings = self.generator.settings()
        settings.temperature = self.config.get("temperature", 0.7)
        
        for token in self.generator.generate(
            prompt=prompt,
            max_new_tokens=max_tokens,
            settings=settings,
            stream=True
        ):
            yield token
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        return {
            "path": self.model_path,
            "format": "EXL2",
            "context_len": self.max_seq_len,
            "cache_q4": self.cache_q4,
            "backend": "exllamav2"
        }


class TabbyAPIRunner(BaseRunner):
    """
    tabbyAPI runner - OpenAI-compatible API with ExLlamaV2 backend.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.api_url = config.get("api_url", "http://localhost:5000")
        self.api_key = config.get("api_key", None)
    
    def generate(self, prompt: str, max_tokens: int = 100) -> Dict[str, Any]:
        """Generate text using tabbyAPI."""
        import httpx
        
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        
        payload = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": self.config.get("temperature", 0.7),
            "top_p": self.config.get("top_p", 0.9),
        }
        
        try:
            response = httpx.post(
                f"{self.api_url}/v1/completions",
                json=payload,
                headers=headers,
                timeout=self.config.get("timeout", 300)
            )
            response.raise_for_status()
            
            data = response.json()
            generation = data["choices"][0]["text"]
            
            return {
                "success": True,
                "generation": generation,
                "prompt_tokens": data.get("usage", {}).get("prompt_tokens", 0),
                "generation_tokens": data.get("usage", {}).get("completion_tokens", 0),
                "backend": "tabby_api"
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    async def generate_stream(self, prompt: str, max_tokens: int = 100) -> AsyncIterator[str]:
        """Stream generation using tabbyAPI."""
        import httpx
        
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        
        payload = {
            "prompt": prompt,
            "max_tokens": max_tokens,
            "stream": True,
        }
        
        async with httpx.AsyncClient() as client:
            async with client.stream(
                "POST",
                f"{self.api_url}/v1/completions",
                json=payload,
                headers=headers
            ) as response:
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        data = line[6:]
                        if data != "[DONE]":
                            import json
                            try:
                                parsed = json.loads(data)
                                yield parsed["choices"][0]["text"]
                            except:
                                pass
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        return {
            "api_url": self.api_url,
            "format": "EXL2/GGUF",
            "context_len": self.context_len,
            "backend": "tabby_api"
        }


class TensorRTRunner(BaseRunner):
    """
    TensorRT-LLM runner for maximum throughput on Ada Lovelace GPUs.
    Requires compute capability >= 8.9.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.engine_dir = config.get("engine_dir", "")
        self.max_batch_size = config.get("max_batch_size", 4)
        self.max_input_len = config.get("max_input_len", self.context_len)
        
        self.runner = None
        self._initialized = False
    
    def _initialize(self):
        """Initialize TensorRT-LLM runner."""
        if self._initialized:
            return
        
        try:
            import tensorrt_llm
            from tensorrt_llm.runtime import ModelRunner
            
            self.runner = ModelRunner.from_engine(self.engine_dir)
            self._initialized = True
        except ImportError:
            raise RuntimeError("TensorRT-LLM not installed.")
        except Exception as e:
            raise RuntimeError(f"Failed to initialize TensorRT-LLM: {e}")
    
    def generate(self, prompt: str, max_tokens: int = 100) -> Dict[str, Any]:
        """Generate text using TensorRT-LLM."""
        self._initialize()
        
        # TensorRT-LLM generation
        with self.runner:
            output = self.runner.generate(
                prompt,
                max_new_tokens=max_tokens,
                temperature=self.config.get("temperature", 0.7),
                top_p=self.config.get("top_p", 0.9),
            )
        
        return {
            "success": True,
            "generation": output,
            "backend": "tensorrt_llm"
        }
    
    async def generate_stream(self, prompt: str, max_tokens: int = 100) -> AsyncIterator[str]:
        """Stream generation using TensorRT-LLM."""
        # TensorRT-LLM streaming
        self._initialize()
        
        with self.runner:
            for token in self.runner.generate(
                prompt,
                max_new_tokens=max_tokens,
                stream=True
            ):
                yield token
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        return {
            "engine_dir": self.engine_dir,
            "max_batch_size": self.max_batch_size,
            "max_input_len": self.max_input_len,
            "backend": "tensorrt_llm"
        }


class OllamaRunner(BaseRunner):
    """
    Ollama runner - Simple local LLM interface.
    Wraps llama.cpp with easy model management.
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.api_url = config.get("api_url", "http://localhost:11434")
        self.model_name = config.get("model_name", "llama3")
    
    def generate(self, prompt: str, max_tokens: int = 100) -> Dict[str, Any]:
        """Generate text using Ollama API."""
        import httpx
        
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": self.config.get("temperature", 0.7),
                "top_p": self.config.get("top_p", 0.9),
            }
        }
        
        try:
            response = httpx.post(
                f"{self.api_url}/api/generate",
                json=payload,
                timeout=self.config.get("timeout", 300)
            )
            response.raise_for_status()
            
            data = response.json()
            generation = data.get("response", "")
            
            return {
                "success": True,
                "generation": generation,
                "prompt_tokens": data.get("prompt_eval_count", 0),
                "generation_tokens": data.get("eval_count", 0),
                "backend": "ollama"
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    async def generate_stream(self, prompt: str, max_tokens: int = 100) -> AsyncIterator[str]:
        """Stream generation using Ollama API."""
        import httpx
        
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": True,
            "options": {
                "num_predict": max_tokens,
                "temperature": self.config.get("temperature", 0.7),
            }
        }
        
        async with httpx.AsyncClient() as client:
            async with client.stream(
                "POST",
                f"{self.api_url}/api/generate",
                json=payload
            ) as response:
                async for line in response.aiter_lines():
                    if line:
                        import json
                        try:
                            data = json.loads(line)
                            yield data.get("response", "")
                        except:
                            pass
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        return {
            "model_name": self.model_name,
            "api_url": self.api_url,
            "backend": "ollama"
        }


def create_runner(backend: str, config: Dict[str, Any]) -> BaseRunner:
    """Factory function to create appropriate runner."""
    runners = {
        "llama_cpp": LlamaCppRunner,
        "vllm": VLLMRunner,
        "exllamav2": ExLlamaV2Runner,
        "tabby_api": TabbyAPIRunner,
        "tensorrt_llm": TensorRTRunner,
        "ollama": OllamaRunner,
    }
    
    runner_class = runners.get(backend.lower())
    if not runner_class:
        raise ValueError(f"Unknown backend: {backend}")
    
    return runner_class(config)


if __name__ == "__main__":
    # Test runner creation
    config = {
        "model_path": "./models/test.gguf",
        "context_len": 4096,
        "batch_size": 1,
        "temperature": 0.7,
    }
    
    runner = create_runner("llama_cpp", config)
    print(f"Created runner: {runner.get_model_info()}")
