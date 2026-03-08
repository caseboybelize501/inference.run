"""
System RAM Scanner - Phase 2 of Bootstrap
Detects system RAM capacity, DDR generation, speed, and theoretical bandwidth.
"""
import subprocess
import re
import psutil
from typing import Optional, Dict, Any
from src.models import SystemRAMInfo


def _parse_dmidecode(output: str) -> Dict[str, Any]:
    """Parse dmidecode -t memory output."""
    result = {
        "ddr_generation": "DDR4",
        "speed_mhz": 4800,
        "channel_count": 2
    }
    
    # Parse DDR generation
    ddr_match = re.search(r'DDR(\d+)', output, re.IGNORECASE)
    if ddr_match:
        result["ddr_generation"] = f"DDR{ddr_match.group(1)}"
    
    # Parse speed
    speed_match = re.search(r'Speed:\s*(\d+)\s*MT/s', output, re.IGNORECASE)
    if not speed_match:
        speed_match = re.search(r'Speed:\s*(\d+)\s*MHz', output, re.IGNORECASE)
    if speed_match:
        result["speed_mhz"] = int(speed_match.group(1))
    
    # Parse channel count (heuristic from number of DIMMs)
    dimm_count = len(re.findall(r'Device Locator:', output))
    if dimm_count >= 4:
        result["channel_count"] = 4  # Quad channel
    elif dimm_count >= 2:
        result["channel_count"] = 2  # Dual channel
    else:
        result["channel_count"] = 1  # Single channel
    
    return result


def _compute_ram_bandwidth(speed_mhz: int, channel_count: int, ddr_gen: str) -> float:
    """
    Compute theoretical RAM bandwidth in GB/s.
    DDR4/DDR5: bandwidth = speed_mhz * 8 (bytes) * channels
    """
    # DDR transfers 8 bytes per clock per channel (64-bit = 8 bytes)
    bandwidth = speed_mhz * 8 * channel_count / 1000
    return round(bandwidth, 1)


def scan_system_ram() -> SystemRAMInfo:
    """
    Scan system RAM using psutil and dmidecode.
    Falls back to estimates if dmidecode unavailable.
    """
    # Get memory info from psutil
    memory = psutil.virtual_memory()
    total_gb = memory.total / (1024 ** 3)
    available_gb = memory.available / (1024 ** 3)
    
    # Try to get detailed info from dmidecode (Linux only)
    ddr_generation = "DDR4"
    speed_mhz = 4800
    channel_count = 2
    
    try:
        result = subprocess.run(
            ['dmidecode', '-t', 'memory'],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0 and result.stdout:
            parsed = _parse_dmidecode(result.stdout)
            ddr_generation = parsed["ddr_generation"]
            speed_mhz = parsed["speed_mhz"]
            channel_count = parsed["channel_count"]
    except (FileNotFoundError, subprocess.TimeoutExpired):
        # dmidecode not available (Windows or permission issue)
        # Estimate based on total RAM
        if total_gb >= 128:
            ddr_generation = "DDR5"
            speed_mhz = 6400
            channel_count = 4
        elif total_gb >= 64:
            ddr_generation = "DDR5"
            speed_mhz = 5600
            channel_count = 2
        else:
            ddr_generation = "DDR4"
            speed_mhz = 3200
            channel_count = 2
    
    # Compute theoretical bandwidth
    theoretical_bw = _compute_ram_bandwidth(speed_mhz, channel_count, ddr_generation)
    
    return SystemRAMInfo(
        total_gb=round(total_gb, 2),
        available_gb=round(available_gb, 2),
        ddr_generation=ddr_generation,
        speed_mhz=speed_mhz,
        channel_count=channel_count,
        theoretical_bandwidth_gb_s=theoretical_bw
    )


def validate_system_ram(ram_info: SystemRAMInfo) -> tuple:
    """
    Validate system RAM scan results.
    Returns (is_valid, error_messages).
    """
    errors = []
    
    if ram_info.total_gb < 32:
        errors.append(f"System RAM {ram_info.total_gb}GB is below recommended 32GB minimum.")
    
    if ram_info.available_gb < ram_info.total_gb * 0.5:
        errors.append("Less than 50% of system RAM available - close other applications.")
    
    return len(errors) == 0, errors


if __name__ == "__main__":
    import json
    ram = scan_system_ram()
    print(json.dumps(ram.model_dump(), indent=2))
