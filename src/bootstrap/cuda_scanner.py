import subprocess
def scan_cuda():
    nvcc_version = subprocess.run(['nvcc', '--version'], capture_output=True, text=True).stdout
    torch_info = subprocess.run(['python', '-c', 'import torch; p=torch.cuda.get_device_properties(0); print(p.total_memory, p.multi_processor_count, p.major, p.minor); print(torch.backends.cuda.flash_sdp_enabled())'], capture_output=True, text=True).stdout
    torch_info_lines = torch_info.split('\n')
    memory_info = torch_info_lines[0].split()
    flash_sdp_enabled = torch_info_lines[1].strip() == 'True'
    return {
        "nvcc_version": nvcc_version,
        "total_memory": int(memory_info[0]),
        "multi_processor_count": int(memory_info[1]),
        "compute_cap": f"{memory_info[2]}.{memory_info[3]}",
        "flash_sdp_enabled": flash_sdp_enabled
    }
