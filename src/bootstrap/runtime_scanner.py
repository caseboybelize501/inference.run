"""
Runtime Scanner - Phase 5 of Bootstrap
Detects installed inference runtimes: llama.cpp, vLLM, ExLlamaV2, FlashAttn, Triton, TensorRT-LLM.
"""
import subprocess
import shutil
from typing import Dict, Optional
from src.models import RuntimeInfo


def _check_command(cmd: str) -> bool:
    """Check if command exists in PATH."""
    return shutil.which(cmd) is not None


def _get_version_python(module: str) -> Optional[str]:
    """Get version of Python module."""
    try:
        result = subprocess.run(
            ['python', '-c', f'import {module}; print({module}.__version__)'],
            capture_output=True,
            text=True,
            timeout=10
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    except:
        pass
    
    # Try python3
    try:
        result = subprocess.run(
            ['python3', '-c', f'import {module}; print({module}.__version__)'],
            capture_output=True,
            text=True,
            timeout=10
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    except:
        pass
    
    return None


def _check_module_import(module: str) -> bool:
    """Check if Python module can be imported."""
    try:
        result = subprocess.run(
            ['python', '-c', f'import {module}'],
            capture_output=True,
            timeout=10
        )
        return result.returncode == 0
    except:
        return False


def scan_llama_cpp() -> RuntimeInfo:
    """Scan for llama.cpp installation."""
    version = None
    available = False
    backend_flags = []
    
    # Check for llama-cli command
    if _check_command('llama-cli'):
        available = True
        try:
            result = subprocess.run(
                ['llama-cli', '--version'],
                capture_output=True,
                text=True,
                timeout=10
            )
            if result.returncode == 0:
                version = result.stdout.strip() or "installed"
        except:
            version = "installed"
    
    # Check for llama-cpp-python
    if _check_module_import('llama_cpp'):
        available = True
        version = _get_version_python('llama_cpp') or "python bindings"
        backend_flags.append("python")
    
    # Check for CUDA backend
    if _check_module_import('llama_cpp'):
        try:
            result = subprocess.run(
                ['python', '-c', 'import llama_cpp; print("CUDA" if llama_cpp.cuda_supported() else "CPU")'],
                capture_output=True,
                text=True,
                timeout=10
            )
            if result.returncode == 0 and "CUDA" in result.stdout:
                backend_flags.append("cuda")
        except:
            pass
    
    return RuntimeInfo(
        name="llama_cpp",
        version=version,
        available=available,
        backend_flags=backend_flags
    )


def scan_vllm() -> RuntimeInfo:
    """Scan for vLLM installation."""
    version = None
    available = False
    backend_flags = []
    
    if _check_module_import('vllm'):
        available = True
        version = _get_version_python('vllm')
        backend_flags.append("python")
        
        # Check for CUDA support
        try:
            result = subprocess.run(
                ['python', '-c', 'import vllm; import torch; print("cuda" if torch.cuda.is_available() else "cpu")'],
                capture_output=True,
                text=True,
                timeout=10
            )
            if result.returncode == 0 and "cuda" in result.stdout:
                backend_flags.append("cuda")
        except:
            pass
    
    return RuntimeInfo(
        name="vllm",
        version=version,
        available=available,
        backend_flags=backend_flags
    )


def scan_exllamav2() -> RuntimeInfo:
    """Scan for ExLlamaV2 installation."""
    version = None
    available = False
    backend_flags = []
    
    if _check_module_import('exllamav2'):
        available = True
        version = _get_version_python('exllamav2')
        backend_flags.append("python")
        backend_flags.append("cuda")
        backend_flags.append("exl2")
    
    return RuntimeInfo(
        name="exllamav2",
        version=version,
        available=available,
        backend_flags=backend_flags
    )


def scan_flash_attn() -> RuntimeInfo:
    """Scan for Flash Attention installation."""
    version = None
    available = False
    backend_flags = []
    
    if _check_module_import('flash_attn'):
        available = True
        version = _get_version_python('flash_attn')
        backend_flags.append("flash_attn_2")
        
        # Check for FA3 support (requires flash-attn >= 2.6 and Ada Lovelace)
        try:
            result = subprocess.run(
                ['python', '-c', 'import flash_attn; v = flash_attn.__version__; print("fa3" if tuple(map(int, v.split(".")[:2])) >= (2, 6) else "fa2")'],
                capture_output=True,
                text=True,
                timeout=10
            )
            if result.returncode == 0:
                if "fa3" in result.stdout:
                    backend_flags.append("flash_attn_3")
        except:
            pass
    
    return RuntimeInfo(
        name="flash_attn",
        version=version,
        available=available,
        backend_flags=backend_flags
    )


def scan_triton() -> RuntimeInfo:
    """Scan for Triton installation."""
    version = None
    available = False
    backend_flags = []
    
    if _check_module_import('triton'):
        available = True
        version = _get_version_python('triton')
        backend_flags.append("triton")
    
    return RuntimeInfo(
        name="triton",
        version=version,
        available=available,
        backend_flags=backend_flags
    )


def scan_xformers() -> RuntimeInfo:
    """Scan for xformers installation."""
    version = None
    available = False
    backend_flags = []
    
    if _check_module_import('xformers'):
        available = True
        version = _get_version_python('xformers')
        backend_flags.append("xformers")
        backend_flags.append("memory_efficient_attention")
    
    return RuntimeInfo(
        name="xformers",
        version=version,
        available=available,
        backend_flags=backend_flags
    )


def scan_tensorrt_llm() -> RuntimeInfo:
    """Scan for TensorRT-LLM installation."""
    version = None
    available = False
    backend_flags = []
    
    # Check for trtllm-build command
    if _check_command('trtllm-build'):
        available = True
        version = "installed"
        backend_flags.append("tensorrt")
    
    # Check for Python module
    if _check_module_import('tensorrt_llm'):
        available = True
        version = _get_version_python('tensorrt_llm') or version
        backend_flags.append("python")
    
    return RuntimeInfo(
        name="tensorrt_llm",
        version=version,
        available=available,
        backend_flags=backend_flags
    )


def scan_runtimes() -> Dict[str, RuntimeInfo]:
    """
    Scan all inference runtimes.
    Returns dict of runtime name -> RuntimeInfo.
    """
    return {
        "llama_cpp": scan_llama_cpp(),
        "vllm": scan_vllm(),
        "exllamav2": scan_exllamav2(),
        "flash_attn": scan_flash_attn(),
        "triton": scan_triton(),
        "xformers": scan_xformers(),
        "tensorrt_llm": scan_tensorrt_llm()
    }


def validate_runtimes(runtimes: Dict[str, RuntimeInfo]) -> tuple:
    """
    Validate runtime scan results.
    Returns (is_valid, error_messages).
    """
    errors = []
    available_count = sum(1 for r in runtimes.values() if r.available)
    
    if available_count == 0:
        errors.append("No inference runtimes detected. Install at least one: llama.cpp, vLLM, or ExLlamaV2.")
        return False, errors
    
    # Check for recommended runtimes
    if not runtimes.get("llama_cpp", RuntimeInfo("", None, False)).available:
        errors.append("llama.cpp not installed - recommended for GGUF quantization flexibility.")
    
    return len(errors) == 0, errors


if __name__ == "__main__":
    import json
    runtimes = scan_runtimes()
    print(json.dumps({k: v.model_dump() for k, v in runtimes.items()}, indent=2))
