"""
GPU Scanner - Phase 1 of Bootstrap
Detects GPU identity, VRAM, compute capability, PCIe bandwidth, memory bandwidth.
Supports both NVIDIA (pynvml) and AMD (rocm-smi).
"""
import subprocess
import re
from typing import Optional, Dict, Any
from src.models import GPUInfo


def _parse_compute_capability(major: int, minor: int) -> tuple:
    """Determine feature support based on compute capability."""
    bf16_support = major >= 8  # Ampere+
    fp8_support = major >= 8 and minor >= 9  # Ada Lovelace+
    flash_attn_support = major >= 7  # Volta+ with proper CUDA
    return bf16_support, fp8_support, flash_attn_support


def _compute_memory_bandwidth(memory_clock_mhz: int, bus_width: int) -> float:
    """Compute theoretical memory bandwidth in GB/s."""
    # GDDR6X: 2x data rate, bus_width in bits
    # Bandwidth = 2 * mem_clock * bus_width / 8 / 1e9
    return 2 * memory_clock_mhz * bus_width / 8 / 1000


def _compute_pcie_bandwidth(pcie_gen: int, link_width: int) -> float:
    """Compute theoretical PCIe bandwidth in GB/s."""
    # PCIe per lane per direction: Gen3=1, Gen4=2, Gen5=4 GB/s
    per_lane_bw = {3: 1.0, 4: 2.0, 5: 4.0}.get(pcie_gen, 2.0)
    return per_lane_bw * link_width


def _get_gpu_bus_width_from_memory_size(memory_gb: float) -> int:
    """Estimate bus width from memory size (heuristic)."""
    # Common configurations
    if memory_gb >= 32:
        return 384  # RTX 3090/4090 Ti class
    elif memory_gb >= 24:
        return 384  # RTX 3090/4090
    elif memory_gb >= 16:
        return 256  # RTX 4070 Ti / 3080
    elif memory_gb >= 12:
        return 192  # RTX 4070 / 3060
    elif memory_gb >= 8:
        return 128  # RTX 4060 / 3050
    else:
        return 128


def scan_nvidia_gpu() -> Optional[GPUInfo]:
    """Scan NVIDIA GPU using nvidia-smi."""
    try:
        import pynvml
        pynvml.nvmlInit()
    except (ImportError, pynvml.NVMLError):
        return None

    try:
        device_count = pynvml.nvmlDeviceGetCount()
        if device_count == 0:
            return None

        # Use first GPU (primary)
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        
        # Get device info
        device_name = pynvml.nvmlDeviceGetName(handle)
        if isinstance(device_name, bytes):
            device_name = device_name.decode('utf-8')
        
        uuid = pynvml.nvmlDeviceGetUUID(handle)
        if isinstance(uuid, bytes):
            uuid = uuid.decode('utf-8')
        
        # Memory info
        memory_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        memory_total_gb = memory_info.total / (1024 ** 3)
        memory_free_gb = memory_info.free / (1024 ** 3)
        
        # Compute capability
        compute_cap = pynvml.nvmlDeviceGetComputeCapability(handle)
        major, minor = compute_cap.major, compute_cap.minor
        
        # Clock speeds
        try:
            sm_clock = pynvml.nvmlDeviceGetMaxClockInfo(handle)
        except:
            sm_clock = 0
        
        try:
            memory_clock = pynvml.nvmlDeviceGetMaxMemoryClock(handle)
        except:
            memory_clock = 0
        
        # Power limit
        try:
            power_limit = pynvml.nvmlDeviceGetPowerManagementLimit(handle) / 1000
        except:
            power_limit = 0
        
        # PCIe info (requires parsing nvidia-smi -q output)
        pcie_gen = 4
        pcie_width = 16
        try:
            result = subprocess.run(
                ['nvidia-smi', '-i', '0', '-q', '-x'],
                capture_output=True, text=True, timeout=5
            )
            output = result.stdout
            # Parse PCIe link info from XML
            gen_match = re.search(r'<current_link_gen>(\d+)</current_link_gen>', output)
            width_match = re.search(r'<current_link_width>(\d+)</current_link_width>', output)
            if gen_match:
                pcie_gen = int(gen_match.group(1))
            if width_match:
                pcie_width = int(width_match.group(1))
        except:
            pass
        
        # Compute derived values
        bf16, fp8, flash_attn = _parse_compute_capability(major, minor)
        bus_width = _get_gpu_bus_width_from_memory_size(memory_total_gb)
        memory_bandwidth = _compute_memory_bandwidth(memory_clock, bus_width)
        pcie_bandwidth = _compute_pcie_bandwidth(pcie_gen, pcie_width)
        
        pynvml.nvmlShutdown()
        
        return GPUInfo(
            name=device_name,
            uuid=uuid,
            memory_total_gb=round(memory_total_gb, 2),
            memory_free_gb=round(memory_free_gb, 2),
            compute_capability=f"{major}.{minor}",
            sm_clock_max_mhz=sm_clock,
            memory_clock_max_mhz=memory_clock,
            power_limit_w=int(power_limit),
            pcie_link_gen=pcie_gen,
            pcie_link_width=pcie_width,
            memory_bandwidth_gb_s=round(memory_bandwidth, 1),
            pcie_bandwidth_gb_s=round(pcie_bandwidth, 1),
            bf16_support=bf16,
            fp8_support=fp8,
            flash_attn_support=flash_attn
        )
    except Exception as e:
        try:
            pynvml.nvmlShutdown()
        except:
            pass
        return None


def scan_amd_gpu() -> Optional[GPUInfo]:
    """Scan AMD GPU using rocm-smi (fallback for NVIDIA)."""
    try:
        result = subprocess.run(
            ['rocm-smi', '--showallinfo'],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode != 0:
            return None
        
        output = result.stdout
        # Parse rocm-smi output (simplified parsing)
        # This is a basic implementation - real parsing would be more robust
        vram_match = re.search(r'VRAM:\s*(\d+)\s*MB', output)
        name_match = re.search(r'Card name:\s*(.+)', output)
        
        if not vram_match:
            return None
        
        vram_mb = int(vram_match.group(1))
        vram_gb = vram_mb / 1024
        
        name = name_match.group(1).strip() if name_match else "AMD GPU"
        
        # AMD doesn't have compute capability in NVIDIA sense
        # RDNA3 ~ compute cap 11, RDNA2 ~ 10
        bf16_support = True  # Most modern AMD GPUs support BF16
        fp8_support = False  # Limited FP8 support
        flash_attn_support = False  # FlashAttn is NVIDIA-specific
        
        # Estimate bandwidth (simplified)
        memory_bandwidth = vram_gb * 4  # Rough estimate
        
        return GPUInfo(
            name=name,
            uuid=None,
            memory_total_gb=round(vram_gb, 2),
            memory_free_gb=round(vram_gb * 0.9, 2),  # Estimate
            compute_capability="10.0",  # AMD equivalent
            sm_clock_max_mhz=0,
            memory_clock_max_mhz=0,
            power_limit_w=0,
            pcie_link_gen=4,
            pcie_link_width=16,
            memory_bandwidth_gb_s=round(memory_bandwidth, 1),
            pcie_bandwidth_gb_s=32.0,
            bf16_support=bf16_support,
            fp8_support=fp8_support,
            flash_attn_support=flash_attn_support
        )
    except Exception:
        return None


def scan_gpu() -> Optional[GPUInfo]:
    """
    Scan for GPU hardware.
    Tries NVIDIA first, then AMD as fallback.
    Returns None if no GPU detected.
    """
    gpu_info = scan_nvidia_gpu()
    if gpu_info:
        return gpu_info
    
    gpu_info = scan_amd_gpu()
    if gpu_info:
        return gpu_info
    
    return None


def validate_gpu(gpu_info: Optional[GPUInfo]) -> tuple:
    """
    Validate GPU scan results.
    Returns (is_valid, error_messages).
    """
    errors = []
    
    if gpu_info is None:
        errors.append("No GPU detected. Install NVIDIA drivers or ROCm for AMD.")
        return False, errors
    
    if gpu_info.memory_total_gb < 16:
        errors.append(f"VRAM {gpu_info.memory_total_gb}GB is below recommended 16GB minimum.")
    
    if not gpu_info.flash_attn_support:
        errors.append("GPU does not support Flash Attention - performance will be limited.")
    
    return len(errors) == 0, errors


if __name__ == "__main__":
    import json
    gpu = scan_gpu()
    if gpu:
        print(json.dumps(gpu.model_dump(), indent=2))
    else:
        print("No GPU detected")
