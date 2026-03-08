"""
Model Workspace Scanner - Phase 6 of Bootstrap
Scans for model files (GGUF, safetensors, EXL2, AWQ, GPTQ) and catalogs them.
Computes SHA256 for deduplication and extracts metadata.
"""
import os
import hashlib
import json
import re
from typing import List, Optional, Dict
from src.models import ModelEntry, ModelFormat, QuantLevel


# Quantization level patterns for filename heuristics
QUANT_PATTERNS = {
    "Q2_K": r'[-_.]q2_k[-_.]|[-_.]q2k[-_.]',
    "Q3_K_S": r'[-_.]q3_k_s[-_.]|[-_.]q3ks[-_.]',
    "Q3_K_M": r'[-_.]q3_k_m[-_.]|[-_.]q3km[-_.]',
    "Q3_K_L": r'[-_.]q3_k_l[-_.]|[-_.]q3kl[-_.]',
    "Q4_0": r'[-_.]q4_0[-_.]',
    "Q4_K_S": r'[-_.]q4_k_s[-_.]|[-_.]q4ks[-_.]',
    "Q4_K_M": r'[-_.]q4_k_m[-_.]|[-_.]q4km[-_.]',
    "Q5_0": r'[-_.]q5_0[-_.]',
    "Q5_K_S": r'[-_.]q5_k_s[-_.]|[-_.]q5ks[-_.]',
    "Q5_K_M": r'[-_.]q5_k_m[-_.]|[-_.]q5km[-_.]',
    "Q6_K": r'[-_.]q6_k[-_.]|[-_.]q6k[-_.]',
    "Q8_0": r'[-_.]q8_0[-_.]|[-_.]q80[-_.]',
    "EXL2_2BPW": r'[-_.]2[-_.]?[0b]?pw[-_.]|2\.0bpw',
    "EXL2_2_5BPW": r'[-_.]2\.?5[-_.]?[0b]?pw[-_.]|2\.5bpw',
    "EXL2_3BPW": r'[-_.]3[-_.]?[0b]?pw[-_.]|3\.0bpw',
    "EXL2_3_5BPW": r'[-_.]3\.?5[-_.]?[0b]?pw[-_.]|3\.5bpw',
    "EXL2_4BPW": r'[-_.]4[-_.]?[0b]?pw[-_.]|4\.0bpw',
    "EXL2_5BPW": r'[-_.]5[-_.]?[0b]?pw[-_.]|5\.0bpw',
    "EXL2_6BPW": r'[-_.]6[-_.]?[0b]?pw[-_.]|6\.0bpw',
    "AWQ_4BIT": r'[-_.]awq[-_.].*4bit|4bit[-_.]awq',
    "GPTQ_4BIT": r'[-_.]gptq[-_.].*4bit|4bit[-_.]gptq',
}

# Model family patterns
MODEL_FAMILY_PATTERNS = {
    "llama": r'llama[-_]?(\d+)',
    "mistral": r'mistral[-_]?',
    "mixtral": r'mixtral[-_]?',
    "qwen": r'qwen[-_]?(\d+)',
    "yi": r'yi[-_]?(\d+)',
    "gemma": r'gemma[-_]?(\d+)',
    "phi": r'phi[-_]?(\d+)',
    "falcon": r'falcon[-_]?(\d+)',
    "mpt": r'mpt[-_]?(\d+)',
}

# Parameter count patterns (in filename)
PARAM_PATTERNS = {
    "7B": r'[-_.]7b[-_.]',
    "8B": r'[-_.]8b[-_.]',
    "13B": r'[-_.]13b[-_.]',
    "14B": r'[-_.]14b[-_.]',
    "34B": r'[-_.]34b[-_.]',
    "35B": r'[-_.]35b[-_.]',
    "45B": r'[-_.]45b[-_.]',
    "70B": r'[-_.]70b[-_.]',
    "72B": r'[-_.]72b[-_.]',
}

# Parameter count estimates (in billions)
PARAM_COUNTS = {
    "7B": 7,
    "8B": 8,
    "13B": 13,
    "14B": 14,
    "34B": 34,
    "35B": 35,
    "45B": 45,
    "70B": 70,
    "72B": 72,
}

# Bytes per parameter by quantization level
BYTES_PER_PARAM = {
    "Q2_K": 0.35,
    "Q3_K_S": 0.42,
    "Q3_K_M": 0.44,
    "Q3_K_L": 0.46,
    "Q4_0": 0.5,
    "Q4_K_S": 0.53,
    "Q4_K_M": 0.55,
    "Q5_0": 0.625,
    "Q5_K_S": 0.65,
    "Q5_K_M": 0.68,
    "Q6_K": 0.75,
    "Q8_0": 1.05,
    "EXL2_2BPW": 0.28,
    "EXL2_2_5BPW": 0.35,
    "EXL2_3BPW": 0.41,
    "EXL2_3_5BPW": 0.48,
    "EXL2_4BPW": 0.53,
    "EXL2_5BPW": 0.65,
    "EXL2_6BPW": 0.79,
    "AWQ_4BIT": 0.55,
    "GPTQ_4BIT": 0.55,
    "FP16": 2.0,
}


def _compute_sha256(file_path: str) -> str:
    """Compute SHA256 hash of file."""
    sha256_hash = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            sha256_hash.update(chunk)
    return sha256_hash.hexdigest()


def _detect_format(filename: str) -> ModelFormat:
    """Detect model format from filename extension."""
    filename_lower = filename.lower()
    if filename_lower.endswith('.gguf'):
        return ModelFormat.GGUF
    elif filename_lower.endswith('.safetensors'):
        return ModelFormat.SAFETENSORS
    elif filename_lower.endswith('.exl2'):
        return ModelFormat.EXL2
    elif 'awq' in filename_lower:
        return ModelFormat.AWQ
    elif 'gptq' in filename_lower:
        return ModelFormat.GPTQ
    elif filename_lower.endswith('.bin'):
        return ModelFormat.BINARY
    return ModelFormat.BINARY


def _detect_quant_level(filename: str, fmt: ModelFormat) -> Optional[QuantLevel]:
    """Detect quantization level from filename heuristics."""
    filename_lower = filename.lower()
    
    for quant_level, pattern in QUANT_PATTERNS.items():
        if re.search(pattern, filename_lower):
            try:
                return QuantLevel(quant_level)
            except ValueError:
                pass
    
    # Default based on format
    if fmt == ModelFormat.GGUF:
        return QuantLevel.Q4_K_M
    elif fmt in [ModelFormat.AWQ, ModelFormat.GPTQ]:
        return QuantLevel.AWQ_4BIT
    elif fmt == ModelFormat.EXL2:
        return QuantLevel.EXL2_4BPW
    
    return None


def _detect_model_family(filename: str) -> Optional[str]:
    """Detect model family from filename heuristics."""
    filename_lower = filename.lower()
    
    for family, pattern in MODEL_FAMILY_PATTERNS.items():
        if re.search(pattern, filename_lower):
            return family
    
    return None


def _detect_param_count(filename: str, config_path: Optional[str] = None) -> Optional[float]:
    """Detect parameter count from filename or config.json."""
    filename_lower = filename.lower()
    
    # Try filename patterns first
    for param_key, pattern in PARAM_PATTERNS.items():
        if re.search(pattern, filename_lower):
            return PARAM_COUNTS.get(param_key)
    
    # Try config.json if available
    if config_path and os.path.exists(config_path):
        try:
            with open(config_path, 'r') as f:
                config = json.load(f)
            
            # Common config keys for parameter count
            if 'num_parameters' in config:
                return config['num_parameters'] / 1e9
            
            # Estimate from hidden_size, num_layers, etc.
            hidden_size = config.get('hidden_size', config.get('n_embd', 4096))
            num_layers = config.get('num_hidden_layers', config.get('n_layer', 32))
            vocab_size = config.get('vocab_size', 32000)
            
            # Rough estimate: params ≈ layers * (hidden^2 * 2 + hidden * vocab)
            estimated_params = num_layers * (hidden_size ** 2 * 2 + hidden_size * vocab_size)
            return estimated_params / 1e9
        except:
            pass
    
    return None


def _get_file_size_gb(file_path: str) -> float:
    """Get file size in GB."""
    size_bytes = os.path.getsize(file_path)
    return size_bytes / (1024 ** 3)


def _find_config_json(model_path: str) -> Optional[str]:
    """Find config.json near model file."""
    model_dir = os.path.dirname(model_path)
    config_path = os.path.join(model_dir, 'config.json')
    
    if os.path.exists(config_path):
        return config_path
    
    # Check parent directory for single-file models
    parent_dir = os.path.dirname(model_dir)
    config_path = os.path.join(parent_dir, 'config.json')
    
    if os.path.exists(config_path):
        return config_path
    
    return None


def scan_model_workspace(workspace_dir: str = "./models") -> List[ModelEntry]:
    """
    Scan workspace for model files.
    Returns list of ModelEntry with metadata.
    """
    models = []
    valid_extensions = {'.gguf', '.safetensors', '.exl2', '.bin'}
    
    if not os.path.exists(workspace_dir):
        return models
    
    for root, _, files in os.walk(workspace_dir):
        for filename in files:
            # Check extension
            ext = os.path.splitext(filename)[1].lower()
            if ext not in valid_extensions and 'awq' not in filename.lower() and 'gptq' not in filename.lower():
                continue
            
            file_path = os.path.join(root, filename)
            
            try:
                # Compute SHA256
                sha256 = _compute_sha256(file_path)
                
                # Detect format
                fmt = _detect_format(filename)
                
                # Detect quantization level
                quant_level = _detect_quant_level(filename, fmt)
                
                # Detect model family
                model_family = _detect_model_family(filename)
                
                # Find config.json for metadata
                config_path = _find_config_json(file_path)
                
                # Detect parameter count
                param_count = _detect_param_count(filename, config_path)
                
                # Get file size
                size_gb = _get_file_size_gb(file_path)
                
                models.append(ModelEntry(
                    path=file_path,
                    sha256=sha256,
                    format=fmt,
                    size_gb=round(size_gb, 2),
                    model_family=model_family,
                    param_count_b=param_count,
                    quant_level=quant_level
                ))
            except Exception as e:
                # Skip files that can't be processed
                continue
    
    return models


def validate_model_workspace(models: List[ModelEntry]) -> tuple:
    """
    Validate model workspace scan results.
    Returns (is_valid, error_messages).
    """
    errors = []
    
    if len(models) == 0:
        errors.append("No model files found in ./models directory.")
        return False, errors
    
    # Check for duplicates (same SHA256)
    sha256_set = set()
    for model in models:
        if model.sha256 in sha256_set:
            errors.append(f"Duplicate model detected: {model.path}")
        sha256_set.add(model.sha256)
    
    return len(errors) == 0, errors


if __name__ == "__main__":
    import json
    models = scan_model_workspace()
    print(json.dumps([m.model_dump() for m in models], indent=2))
