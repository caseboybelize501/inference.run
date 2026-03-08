from src.bootstrap.gpu_scanner import GPUScanner
from src.bootstrap.system_ram_scanner import scan_system_ram
from src.bootstrap.nvme_scanner import scan_nvme
from src.bootstrap.cuda_scanner import scan_cuda
from src.bootstrap.runtime_scanner import scan_runtimes
from src.bootstrap.model_workspace_scanner import scan_model_workspace
from src.bootstrap.server_probe import probe_servers
class InferenceSystemProfile:
    def __init__(self):
        gpu_scanner = GPUScanner()
        self.gpu_info = gpu_scanner.scan()
        self.system_ram = scan_system_ram()
        self.nvme_info = scan_nvme()
        self.cuda_info = scan_cuda()
        self.runtimes = scan_runtimes()
        self.model_workspace = scan_model_workspace()
        self.server_status = probe_servers()
        self.gpu_detected = len(self.gpu_info) > 0
        self.vram_free_gb = self.gpu_info[0]["memory_free_gb"] if self.gpu_detected else 0
        self.runtimes_available = [k for k, v in self.runtimes.items() if v]
        self.consecutive_passes = 0
        self.memory_hit_rate = 0.0

    def get_profile(self):
        return {
            "gpu_info": self.gpu_info,
            "system_ram": self.system_ram,
            "nvme_info": self.nvme_info,
            "cuda_info": self.cuda_info,
            "runtimes": self.runtimes,
            "model_workspace": self.model_workspace,
            "server_status": self.server_status
        }
