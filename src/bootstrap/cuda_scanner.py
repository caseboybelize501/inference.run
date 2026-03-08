"""
CUDA Scanner - Phase 4 of Bootstrap
Detects CUDA version, compute capability, and PyTorch CUDA support.
"""
import subprocess
import re
from typing import Optional
from src.models import CUDAInfo


def _parse_cuda_version(output: str) -> str:
    """Parse CUDA version from nvcc --version output."""
    # Example: "Cuda compilation tools, release 12.1, V12.1.105"
    match = re.search(r'release\s+(\d+\.\d+)', output, re.IGNORECASE)
    if match:
        return match.group(1)
    return "unknown"


def _parse_compute_capability(major: int, minor: int) -> str:
    """Format compute capability as string."""
    return f"{major}.{minor}"


def scan_cuda() -> Optional[CUDAInfo]:
    """
    Scan CUDA toolkit and PyTorch CUDA support.
    Returns CUDAInfo or None if CUDA not available.
    """
    cuda_version = "unknown"
    compute_cap = "0.0"
    sm_count = 0
    total_memory = 0
    bf16_support = False
    fp8_support = False
    flash_sdp_enabled = False
    
    # Try nvcc --version
    try:
        result = subprocess.run(
            ['nvcc', '--version'],
            capture_output=True,
            text=True,
            timeout=10
        )
        if result.returncode == 0 and result.stdout:
            cuda_version = _parse_cuda_version(result.stdout)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    
    # Try PyTorch for detailed GPU info
    try:
        import torch
        
        if not torch.cuda.is_available():
            # CUDA not available in PyTorch
            if cuda_version != "unknown":
                # CUDA toolkit installed but PyTorch not using it
                pass
            return None
        
        props = torch.cuda.get_device_properties(0)
        total_memory = props.total_memory
        sm_count = props.multi_processor_count
        major, minor = props.major, props.minor
        compute_cap = _parse_compute_capability(major, minor)
        
        # Feature flags based on compute capability
        bf16_support = major >= 8  # Ampere+
        fp8_support = major >= 8 and minor >= 9  # Ada Lovelace+
        
        # Check Flash SDP availability
        try:
            flash_sdp_enabled = torch.backends.cuda.flash_sdp_enabled()
        except:
            flash_sdp_enabled = False
        
    except ImportError:
        # PyTorch not installed
        return None
    except Exception as e:
        # PyTorch installed but CUDA error
        return None
    
    return CUDAInfo(
        cuda_version=cuda_version,
        compute_capability=compute_cap,
        sm_count=sm_count,
        total_memory_bytes=total_memory,
        bf16_support=bf16_support,
        fp8_support=fp8_support,
        flash_sdp_enabled=flash_sdp_enabled
    )


def validate_cuda(cuda_info: Optional[CUDAInfo]) -> tuple:
    """
    Validate CUDA scan results.
    Returns (is_valid, error_messages).
    """
    errors = []
    
    if cuda_info is None:
        errors.append("CUDA not available. Install CUDA toolkit and PyTorch with CUDA support.")
        return False, errors
    
    if cuda_info.cuda_version == "unknown":
        errors.append("CUDA toolkit version unknown. Install nvcc (CUDA toolkit).")
    
    # Check compute capability
    try:
        major = int(cuda_info.compute_capability.split('.')[0])
        if major < 7:
            errors.append(f"Compute capability {cuda_info.compute_capability} is below recommended 7.0 (Volta).")
    except:
        pass
    
    if not cuda_info.flash_sdp_enabled:
        errors.append("Flash SDP not enabled. Install flash-attn for better performance.")
    
    return len(errors) == 0, errors


if __name__ == "__main__":
    import json
    cuda = scan_cuda()
    if cuda:
        print(json.dumps(cuda.model_dump(), indent=2))
    else:
        print("CUDA not available")
