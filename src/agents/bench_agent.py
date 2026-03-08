class BenchAgent:
    def __init__(self, system_profile):
        self.system_profile = system_profile

    def run_benchmark(self, config):
        # Placeholder for benchmarking logic
        return {
            "config_hash": config,
            "runs": [],
            "peak_decode_tps": 0,
            "peak_at_batch": 0,
            "peak_at_ctx": 0,
            "memory_bound_regime": False,
            "compute_bound_regime": False
        }
