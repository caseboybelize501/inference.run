"""
NVMe Scanner - Phase 3 of Bootstrap
Detects NVMe devices and measures sequential read bandwidth.
"""
import subprocess
import json
import os
import tempfile
from typing import Optional, List, Dict, Any
from src.models import NVMeInfo


def _parse_nvme_list(output: str) -> List[Dict[str, Any]]:
    """Parse 'nvme list' command output."""
    devices = []
    lines = output.strip().split('\n')
    
    # Skip header lines
    for line in lines[2:]:  # Skip header
        parts = line.split()
        if len(parts) >= 4:
            devices.append({
                "device": parts[0],
                "model": ' '.join(parts[1:-2]),
                "capacity": parts[-2]
            })
    
    return devices


def _run_fio_benchmark(size_mb: int = 512) -> Optional[float]:
    """
    Run fio sequential read benchmark.
    Returns read bandwidth in MB/s.
    """
    try:
        # Create temp file for benchmark
        with tempfile.NamedTemporaryFile(delete=False) as f:
            test_file = f.name
        
        fio_cmd = [
            'fio',
            '--name=bw_test',
            '--filename=' + test_file,
            '--rw=read',
            '--bs=128k',
            f'--size={size_mb}m',
            '--numjobs=4',
            '--direct=1',
            '--ioengine=libaio',
            '--output-format=json',
            '--runtime=30',
            '--time_based'
        ]
        
        result = subprocess.run(
            fio_cmd,
            capture_output=True,
            text=True,
            timeout=60
        )
        
        # Cleanup
        try:
            os.unlink(test_file)
        except:
            pass
        
        if result.returncode != 0:
            return None
        
        data = json.loads(result.stdout)
        read_bw = data['jobs'][0]['read']['bw']
        return float(read_bw)
    
    except (FileNotFoundError, subprocess.TimeoutExpired, json.JSONDecodeError):
        # Fallback: estimate based on NVMe generation
        return None


def _estimate_nvme_speed(device: str) -> float:
    """Estimate NVMe speed based on device model heuristics."""
    device_lower = device.lower()
    
    if 'gen5' in device_lower or 'pcie 5' in device_lower:
        return 10000  # PCIe 5.0 NVMe
    elif 'gen4' in device_lower or 'pcie 4' in device_lower:
        return 7000  # PCIe 4.0 NVMe
    elif 'nvme' in device_lower:
        return 3500  # PCIe 3.0 NVMe
    else:
        return 500  # SATA SSD fallback


def scan_nvme() -> Optional[NVMeInfo]:
    """
    Scan NVMe devices and benchmark read speed.
    Returns info for primary (first) NVMe device.
    """
    devices = []
    
    # Try nvme list command (Linux)
    try:
        result = subprocess.run(
            ['nvme', 'list'],
            capture_output=True,
            text=True,
            timeout=10
        )
        if result.returncode == 0 and result.stdout:
            parsed = _parse_nvme_list(result.stdout)
            devices.extend(parsed)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    
    # Fallback: scan /dev/nvme* (Linux) or use psutil (cross-platform)
    if not devices:
        try:
            import psutil
            partitions = psutil.disk_partitions()
            for partition in partitions:
                if 'nvme' in partition.device.lower():
                    devices.append({
                        "device": partition.device,
                        "model": "NVMe SSD",
                        "capacity": "Unknown"
                    })
        except:
            pass
    
    # Fallback: check common NVMe paths (Windows)
    if not devices:
        # On Windows, we'd need WMI or PowerShell
        # For now, return None if no devices found
        return None
    
    if not devices:
        return None
    
    # Use first NVMe device
    primary_device = devices[0]
    device_name = primary_device.get("device", "/dev/nvme0n1")
    model_name = primary_device.get("model", "NVMe SSD")
    
    # Parse capacity
    capacity_str = primary_device.get("capacity", "500GB")
    capacity_gb = 500
    if 'GB' in capacity_str:
        capacity_gb = int(''.join(filter(str.isdigit, capacity_str)))
    elif 'TB' in capacity_str:
        capacity_gb = int(''.join(filter(str.isdigit, capacity_str))) * 1024
    
    # Run or estimate bandwidth
    read_bw = _run_fio_benchmark()
    if read_bw is None:
        read_bw = _estimate_nvme_speed(model_name)
    
    # Compute load estimate (seconds per GB)
    load_estimate = 1024 / read_bw if read_bw > 0 else 2.0
    
    return NVMeInfo(
        device=device_name,
        model=model_name,
        capacity_gb=capacity_gb,
        read_bw_mb_s=round(read_bw, 1),
        load_estimate_s_per_gb=round(load_estimate, 2)
    )


def validate_nvme(nvme_info: Optional[NVMeInfo]) -> tuple:
    """
    Validate NVMe scan results.
    Returns (is_valid, error_messages).
    """
    errors = []
    
    if nvme_info is None:
        errors.append("No NVMe device detected. SSD storage recommended for model loading.")
        return False, errors
    
    if nvme_info.read_bw_mb_s < 500:
        errors.append(f"NVMe read bandwidth {nvme_info.read_bw_mb_s}MB/s is low. Consider PCIe 4.0+ NVMe.")
    
    if nvme_info.capacity_gb < 256:
        errors.append(f"NVMe capacity {nvme_info.capacity_gb}GB may be insufficient for multiple models.")
    
    return len(errors) == 0, errors


if __name__ == "__main__":
    import json
    nvme = scan_nvme()
    if nvme:
        print(json.dumps(nvme.model_dump(), indent=2))
    else:
        print("No NVMe device detected")
