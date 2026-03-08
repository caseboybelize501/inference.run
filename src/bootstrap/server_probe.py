import httpx
def probe_servers():
    servers = {
        11434: "ollama",
        8000: "vllm",
        7860: "gradio",
        5000: "tabbyAPI",
        1234: "LM Studio",
        5001: "tabby"
    }
    results = {}
    for port, name in servers.items():
        try:
            response = httpx.get(f'http://localhost:{port}')
            if response.status_code == 200:
                results[name] = True
            else:
                results[name] = False
        except httpx.RequestError:
            results[name] = False
    return results
