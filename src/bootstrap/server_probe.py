"""
Server Probe - Phase 7 of Bootstrap
Probes common inference server ports to detect running services.
"""
import httpx
from typing import Dict
from src.models import ServerStatus


# Common inference server ports
SERVER_PORTS = {
    11434: "ollama",
    8000: "vllm",
    7860: "gradio",
    5000: "tabby_api",
    1234: "lm_studio",
    5001: "tabby",
    8080: "text_generation_inference",
    8081: "llama_cpp_server",
}


def probe_port(port: int, timeout_ms: int = 1000) -> bool:
    """
    Probe a single port for HTTP response.
    Returns True if server responds with 2xx/3xx status.
    """
    try:
        response = httpx.get(
            f'http://localhost:{port}',
            timeout=timeout_ms / 1000
        )
        return 200 <= response.status_code < 400
    except httpx.RequestError:
        return False
    except Exception:
        return False


def probe_servers() -> ServerStatus:
    """
    Probe all known inference server ports.
    Returns ServerStatus with availability of each service.
    """
    results = {
        "ollama": False,
        "vllm": False,
        "gradio": False,
        "tabby_api": False,
        "lm_studio": False,
        "tabby": False,
    }
    
    for port, name in SERVER_PORTS.items():
        if name in results:
            results[name] = probe_port(port)
    
    return ServerStatus(**results)


def validate_servers(server_status: ServerStatus) -> tuple:
    """
    Validate server probe results.
    Returns (is_valid, error_messages).
    """
    errors = []
    
    # No servers running is not an error - just informational
    running_servers = [name for name, running in server_status.model_dump().items() if running]
    
    if not running_servers:
        # Informational only - not a validation error
        pass
    
    return True, errors


if __name__ == "__main__":
    import json
    status = probe_servers()
    print(json.dumps(status.model_dump(), indent=2))
