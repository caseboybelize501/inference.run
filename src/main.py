from fastapi import FastAPI
from src.bootstrap.system_profile import InferenceSystemProfile

app = FastAPI()

@app.get("/api/system/profile")
def get_system_profile():
    profile = InferenceSystemProfile()
    return profile.get_profile()

@app.get("/health")
def health_check():
    profile = InferenceSystemProfile()
    return {
        "gpu_detected": profile.gpu_detected,
        "vram_free_gb": profile.vram_free_gb,
        "runtimes_available": profile.runtimes_available,
        "consecutive_passes": profile.consecutive_passes,
        "memory_hit_rate": profile.memory_hit_rate
    }
