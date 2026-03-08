"""
Inference System Profile - Aggregates all bootstrap scanner results.
Validates system readiness and provides unified hardware/runtime profile.
"""
from typing import Optional, List, Dict, Any
from src.models import (
    InferenceSystemProfile, GPUInfo, SystemRAMInfo, NVMeInfo,
    CUDAInfo, RuntimeInfo, ModelEntry, ServerStatus
)
from src.bootstrap.gpu_scanner import scan_gpu, validate_gpu
from src.bootstrap.system_ram_scanner import scan_system_ram, validate_system_ram
from src.bootstrap.nvme_scanner import scan_nvme, validate_nvme
from src.bootstrap.cuda_scanner import scan_cuda, validate_cuda
from src.bootstrap.runtime_scanner import scan_runtimes, validate_runtimes
from src.bootstrap.model_workspace_scanner import scan_model_workspace, validate_model_workspace
from src.bootstrap.server_probe import probe_servers, validate_servers
from src.bootstrap.dedup_registry import get_registry


class InferenceSystemProfileBuilder:
    """
    Builds and validates the complete InferenceSystemProfile.
    Executes all 7 bootstrap phases in order.
    """
    
    def __init__(self):
        self.gpu_info: Optional[GPUInfo] = None
        self.system_ram: Optional[SystemRAMInfo] = None
        self.nvme_info: Optional[NVMeInfo] = None
        self.cuda_info: Optional[CUDAInfo] = None
        self.runtimes: Dict[str, RuntimeInfo] = {}
        self.models: List[ModelEntry] = []
        self.server_status: Optional[ServerStatus] = None
        self.validation_errors: List[str] = []
        self.validated: bool = False
    
    def run_all_scanners(self) -> "InferenceSystemProfileBuilder":
        """
        Run all bootstrap scanners in order.
        Phase 1-7 as specified in requirements.
        """
        # Phase 1: GPU detection
        self.gpu_info = scan_gpu()
        
        # Phase 2: System RAM
        self.system_ram = scan_system_ram()
        
        # Phase 3: NVMe storage
        self.nvme_info = scan_nvme()
        
        # Phase 4: CUDA toolkit
        self.cuda_info = scan_cuda()
        
        # Phase 5: Runtime inventory
        self.runtimes = scan_runtimes()
        
        # Phase 6: Model workspace
        self.models = scan_model_workspace()
        
        # Phase 7: Server probe
        self.server_status = probe_servers()
        
        return self
    
    def validate(self) -> "InferenceSystemProfileBuilder":
        """
        Validate all scan results.
        Collects validation errors.
        """
        self.validation_errors = []
        
        # Validate GPU (critical)
        gpu_valid, gpu_errors = validate_gpu(self.gpu_info)
        self.validation_errors.extend(gpu_errors)
        
        # Validate system RAM
        ram_valid, ram_errors = validate_system_ram(self.system_ram)
        self.validation_errors.extend(ram_errors)
        
        # Validate NVMe (informational)
        nvme_valid, nvme_errors = validate_nvme(self.nvme_info)
        # Don't fail on NVMe - just informational
        
        # Validate CUDA (critical for GPU inference)
        cuda_valid, cuda_errors = validate_cuda(self.cuda_info)
        self.validation_errors.extend(cuda_errors)
        
        # Validate runtimes
        runtime_valid, runtime_errors = validate_runtimes(self.runtimes)
        self.validation_errors.extend(runtime_errors)
        
        # Validate model workspace (informational)
        model_valid, model_errors = validate_model_workspace(self.models)
        # Don't fail on empty workspace
        
        # Validate servers (informational)
        server_valid, server_errors = validate_servers(self.server_status)
        # Don't fail on no servers
        
        # System is validated if critical components pass
        self.validated = gpu_valid and cuda_valid and runtime_valid
        
        return self
    
    def build(self) -> InferenceSystemProfile:
        """Build the final InferenceSystemProfile."""
        return InferenceSystemProfile(
            gpu_info=self.gpu_info,
            system_ram=self.system_ram,
            nvme_info=self.nvme_info,
            cuda_info=self.cuda_info,
            runtimes={k: v.model_dump() for k, v in self.runtimes.items()},
            models=[m.model_dump() for m in self.models],
            server_status=self.server_status.model_dump() if self.server_status else None,
            validated=self.validated,
            validation_errors=self.validation_errors
        )


def build_system_profile() -> InferenceSystemProfile:
    """
    Build and validate complete system profile.
    This is the main entry point for bootstrap.
    """
    builder = InferenceSystemProfileBuilder()
    builder.run_all_scanners()
    builder.validate()
    return builder.build()


def get_available_runtimes(profile: InferenceSystemProfile) -> List[str]:
    """Extract list of available runtime names from profile."""
    if not profile.runtimes:
        return []
    return [name for name, info in profile.runtimes.items() if info.get("available", False)]


def get_vram_info(profile: InferenceSystemProfile) -> Dict[str, float]:
    """Extract VRAM info from profile."""
    if not profile.gpu_info:
        return {"total_gb": 0, "free_gb": 0}
    return {
        "total_gb": profile.gpu_info.get("memory_total_gb", 0),
        "free_gb": profile.gpu_info.get("memory_free_gb", 0)
    }


if __name__ == "__main__":
    import json
    profile = build_system_profile()
    print(json.dumps(profile.model_dump(), indent=2, default=str))
