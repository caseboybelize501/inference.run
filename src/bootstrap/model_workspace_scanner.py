import os
import hashlib
def scan_model_workspace():
    models = []
    for root, _, files in os.walk("./models/"):
        for file in files:
            if file.endswith((".gguf", ".safetensors", ".exl2", ".awq", ".bin")):
                file_path = os.path.join(root, file)
                sha256_hash = hashlib.sha256(open(file_path, "rb").read()).hexdigest()
                models.append({
                    "path": file_path,
                    "sha256": sha256_hash
                })
    return models
