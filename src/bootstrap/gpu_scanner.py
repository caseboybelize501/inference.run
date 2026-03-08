import subprocess
import pynvml

class GPUScanner:
    def __init__(self):
        pynvml.nvmlInit()

    def scan(self):
        device_count = pynvml.nvmlDeviceGetCount()
        gpu_info = []
        for i in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            memory_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            device_name = pynvml.nvmlDeviceGetName(handle)
            compute_capability = pynvml.nvmlDeviceGetComputeCapability(handle)
            gpu_info.append({
                "name": device_name.decode(),
                "memory_total_gb": memory_info.total / (1024 ** 3),
                "memory_free_gb": memory_info.free / (1024 ** 3),
                "compute_capability": f"{compute_capability.major}.{compute_capability.minor}"
            })
        pynvml.nvmlShutdown()
        return gpu_info
