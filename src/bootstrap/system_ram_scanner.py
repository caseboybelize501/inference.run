import psutil
def scan_system_ram():
    memory = psutil.virtual_memory()
    return {
        "total_gb": memory.total / (1024 ** 3),
        "available_gb": memory.available / (1024 ** 3)
    }
