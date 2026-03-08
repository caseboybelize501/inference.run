"""
Dedup Registry - SHA256-based deduplication for models, benchmarks, and quantization runs.
Prevents re-running identical configurations.
"""
import os
import json
import hashlib
from typing import Dict, Set, Optional, Any
from datetime import datetime


class DedupRegistry:
    """
    Registry for deduplicating model files, benchmark configs, and quantization runs.
    Uses SHA256 hashes to identify unique items.
    """
    
    def __init__(self, storage_dir: str = "./.registry"):
        self.storage_dir = storage_dir
        self.model_registry: Dict[str, Dict] = {}  # sha256 -> metadata
        self.benchmark_registry: Dict[str, Dict] = {}  # config_hash -> result_hash
        self.quant_registry: Dict[str, Dict] = {}  # source_sha256 + quant_config_hash -> result
        
        self._load()
    
    def _load(self):
        """Load registry from disk."""
        if not os.path.exists(self.storage_dir):
            os.makedirs(self.storage_dir)
        
        # Load model registry
        model_path = os.path.join(self.storage_dir, "models.json")
        if os.path.exists(model_path):
            try:
                with open(model_path, 'r') as f:
                    self.model_registry = json.load(f)
            except:
                self.model_registry = {}
        
        # Load benchmark registry
        bench_path = os.path.join(self.storage_dir, "benchmarks.json")
        if os.path.exists(bench_path):
            try:
                with open(bench_path, 'r') as f:
                    self.benchmark_registry = json.load(f)
            except:
                self.benchmark_registry = {}
        
        # Load quant registry
        quant_path = os.path.join(self.storage_dir, "quantization.json")
        if os.path.exists(quant_path):
            try:
                with open(quant_path, 'r') as f:
                    self.quant_registry = json.load(f)
            except:
                self.quant_registry = {}
    
    def _save(self):
        """Save registry to disk."""
        try:
            with open(os.path.join(self.storage_dir, "models.json"), 'w') as f:
                json.dump(self.model_registry, f, indent=2)
            
            with open(os.path.join(self.storage_dir, "benchmarks.json"), 'w') as f:
                json.dump(self.benchmark_registry, f, indent=2)
            
            with open(os.path.join(self.storage_dir, "quantization.json"), 'w') as f:
                json.dump(self.quant_registry, f, indent=2)
        except Exception as e:
            pass  # Silent fail - registry is cache, not critical
    
    def _compute_config_hash(self, config: Dict[str, Any]) -> str:
        """Compute SHA256 hash of configuration dict."""
        config_str = json.dumps(config, sort_keys=True)
        return hashlib.sha256(config_str.encode()).hexdigest()[:16]
    
    # ============== Model Registry ==============
    
    def register_model(self, sha256: str, metadata: Dict[str, Any]) -> bool:
        """
        Register a model file by SHA256.
        Returns True if newly registered, False if duplicate.
        """
        if sha256 in self.model_registry:
            return False
        
        self.model_registry[sha256] = {
            **metadata,
            "registered_at": datetime.now().isoformat()
        }
        self._save()
        return True
    
    def is_model_registered(self, sha256: str) -> bool:
        """Check if model SHA256 is registered."""
        return sha256 in self.model_registry
    
    def get_model_metadata(self, sha256: str) -> Optional[Dict[str, Any]]:
        """Get metadata for registered model."""
        return self.model_registry.get(sha256)
    
    # ============== Benchmark Registry ==============
    
    def register_benchmark(self, config: Dict[str, Any], result_hash: str) -> bool:
        """
        Register a benchmark result by config hash.
        Returns True if newly registered, False if duplicate.
        """
        config_hash = self._compute_config_hash(config)
        
        if config_hash in self.benchmark_registry:
            return False
        
        self.benchmark_registry[config_hash] = {
            "result_hash": result_hash,
            "registered_at": datetime.now().isoformat()
        }
        self._save()
        return True
    
    def is_benchmark_duplicate(self, config: Dict[str, Any]) -> bool:
        """Check if benchmark config has been run before."""
        config_hash = self._compute_config_hash(config)
        return config_hash in self.benchmark_registry
    
    def get_benchmark_result_hash(self, config: Dict[str, Any]) -> Optional[str]:
        """Get result hash for benchmark config."""
        config_hash = self._compute_config_hash(config)
        entry = self.benchmark_registry.get(config_hash)
        return entry["result_hash"] if entry else None
    
    # ============== Quantization Registry ==============
    
    def register_quantization(self, source_sha256: str, quant_config: Dict[str, Any], 
                               result_hash: str) -> bool:
        """
        Register a quantization run.
        Returns True if newly registered, False if duplicate.
        """
        quant_config_hash = self._compute_config_hash(quant_config)
        registry_key = f"{source_sha256}:{quant_config_hash}"
        
        if registry_key in self.quant_registry:
            return False
        
        self.quant_registry[registry_key] = {
            "source_sha256": source_sha256,
            "quant_config_hash": quant_config_hash,
            "result_hash": result_hash,
            "registered_at": datetime.now().isoformat()
        }
        self._save()
        return True
    
    def is_quantization_duplicate(self, source_sha256: str, 
                                   quant_config: Dict[str, Any]) -> bool:
        """Check if quantization run has been done before."""
        quant_config_hash = self._compute_config_hash(quant_config)
        registry_key = f"{source_sha256}:{quant_config_hash}"
        return registry_key in self.quant_registry
    
    def get_quantization_result(self, source_sha256: str, 
                                 quant_config: Dict[str, Any]) -> Optional[str]:
        """Get result hash for quantization run."""
        quant_config_hash = self._compute_config_hash(quant_config)
        registry_key = f"{source_sha256}:{quant_config_hash}"
        entry = self.quant_registry.get(registry_key)
        return entry["result_hash"] if entry else None
    
    # ============== Statistics ==============
    
    def get_stats(self) -> Dict[str, int]:
        """Get registry statistics."""
        return {
            "models": len(self.model_registry),
            "benchmarks": len(self.benchmark_registry),
            "quantizations": len(self.quant_registry)
        }


# Global registry instance
_registry: Optional[DedupRegistry] = None


def get_registry(storage_dir: str = "./.registry") -> DedupRegistry:
    """Get or create global registry instance."""
    global _registry
    if _registry is None:
        _registry = DedupRegistry(storage_dir)
    return _registry


if __name__ == "__main__":
    registry = get_registry()
    print(f"Registry stats: {registry.get_stats()}")
