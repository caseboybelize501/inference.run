import subprocess
def scan_runtimes():
    runtimes = {}
    runtimes['llama_cli'] = subprocess.run(['which', 'llama-cli'], capture_output=True, text=True).stdout.strip()
    runtimes['vllm'] = subprocess.run(['python', '-c', 'import vllm; print(vllm.__version__)'], capture_output=True, text=True).stdout.strip()
    runtimes['exllamav2'] = subprocess.run(['python', '-c', 'import exllamav2'], capture_output=True, text=True).stdout.strip()
    runtimes['flash_attn'] = subprocess.run(['python', '-c', 'import flash_attn; print(flash_attn.__version__)'], capture_output=True, text=True).stdout.strip()
    runtimes['triton'] = subprocess.run(['python', '-c', 'import triton; print(triton.__version__)'], capture_output=True, text=True).stdout.strip()
    runtimes['trtllm'] = subprocess.run(['which', 'trtllm-build'], capture_output=True, text=True).stdout.strip()
    return runtimes
