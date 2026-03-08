import React, { useState, useEffect } from 'react';

function BenchmarkDashboard() {
    const [health, setHealth] = useState(null);
    const [benchmarkResults, setBenchmarkResults] = useState([]);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState(null);

    useEffect(() => {
        fetchHealth();
    }, []);

    const fetchHealth = async () => {
        try {
            const response = await fetch('/health');
            const data = await response.json();
            setHealth(data);
            setLoading(false);
        } catch (err) {
            setError(err.message);
            setLoading(false);
        }
    };

    const runBenchmark = async () => {
        try {
            const response = await fetch('/api/runtime/optimize', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    model: './models/test.gguf',
                    context: 4096,
                    workload: 'single_user',
                    batch_size: 1
                })
            });
            const data = await response.json();
            setBenchmarkResults(prev => [...prev, data]);
        } catch (err) {
            setError(err.message);
        }
    };

    if (loading) return <div className="loading">Loading...</div>;
    if (error) return <div className="error">Error: {error}</div>;

    return (
        <div className="benchmark-dashboard">
            <h1>🚀 Benchmark Dashboard</h1>
            
            <div className="health-status card">
                <h2>System Health</h2>
                <div className="health-grid">
                    <div className="health-item">
                        <span className="label">GPU Detected</span>
                        <span className={`value ${health.gpu_detected ? 'ok' : 'error'}`}>
                            {health.gpu_detected ? '✓ Yes' : '✗ No'}
                        </span>
                    </div>
                    <div className="health-item">
                        <span className="label">Free VRAM</span>
                        <span className="value">{health.vram_free_gb} GB</span>
                    </div>
                    <div className="health-item">
                        <span className="label">Runtimes</span>
                        <span className="value">{health.runtimes_available.join(', ') || 'None'}</span>
                    </div>
                    <div className="health-item">
                        <span className="label">Consecutive Passes</span>
                        <span className="value">{health.consecutive_passes}</span>
                    </div>
                    <div className="health-item">
                        <span className="label">Memory Hit Rate</span>
                        <span className="value">{(health.memory_hit_rate * 100).toFixed(0)}%</span>
                    </div>
                    <div className="health-item">
                        <span className="label">System Validated</span>
                        <span className={`value ${health.system_validated ? 'ok' : 'warning'}`}>
                            {health.system_validated ? '✓ Yes' : '⚠ Pending'}
                        </span>
                    </div>
                </div>
            </div>

            <div className="actions card">
                <h2>Actions</h2>
                <button onClick={runBenchmark} className="btn-primary">
                    Run Optimization
                </button>
                <button onClick={fetchHealth} className="btn-secondary">
                    Refresh Status
                </button>
            </div>

            {benchmarkResults.length > 0 && (
                <div className="results card">
                    <h2>Optimization Results</h2>
                    {benchmarkResults.map((result, idx) => (
                        <div key={idx} className="result-item">
                            <h3>Run #{idx + 1}</h3>
                            <div className="result-grid">
                                <div className="result-section">
                                    <h4>Quantization</h4>
                                    <p>Format: {result.quant_selection?.quant_format}</p>
                                    <p>Level: {result.quant_selection?.quant_level}</p>
                                    <p>VRAM Model: {result.quant_selection?.vram_model_gb} GB</p>
                                    <p>Predicted TPS: {result.quant_selection?.predicted_decode_tps}</p>
                                </div>
                                <div className="result-section">
                                    <h4>Kernel</h4>
                                    <p>Attention: {result.kernel_selection?.attention_kernel}</p>
                                    <p>Chunked Prefill: {result.kernel_selection?.chunked_prefill ? 'Yes' : 'No'}</p>
                                    <p>Paged Attention: {result.kernel_selection?.paged_attention ? 'Yes' : 'No'}</p>
                                </div>
                                <div className="result-section">
                                    <h4>Runtime</h4>
                                    <p>Backend: {result.runtime_selection?.backend}</p>
                                    <p>KV Cache: {result.runtime_selection?.kv_cache_dtype}</p>
                                    <p>Predicted TPS: {result.runtime_selection?.predicted_decode_tps}</p>
                                </div>
                                <div className="result-section">
                                    <h4>VRAM Budget</h4>
                                    <p>Model: {result.vram_budget?.model_vram_gb} GB</p>
                                    <p>KV Cache: {result.vram_budget?.kv_cache_vram_gb} GB</p>
                                    <p>Headroom: {result.vram_budget?.headroom_gb} GB</p>
                                    <p>Fits: {result.vram_budget?.fits ? '✓' : '✗'}</p>
                                </div>
                            </div>
                        </div>
                    ))}
                </div>
            )}

            <style jsx>{`
                .benchmark-dashboard {
                    padding: 20px;
                    max-width: 1200px;
                    margin: 0 auto;
                }
                h1 {
                    color: #333;
                    margin-bottom: 20px;
                }
                .card {
                    background: #fff;
                    border-radius: 8px;
                    padding: 20px;
                    margin-bottom: 20px;
                    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                }
                .health-grid {
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                    gap: 15px;
                }
                .health-item {
                    display: flex;
                    flex-direction: column;
                }
                .label {
                    font-size: 12px;
                    color: #666;
                    text-transform: uppercase;
                }
                .value {
                    font-size: 24px;
                    font-weight: bold;
                    color: #333;
                }
                .value.ok { color: #22c55e; }
                .value.error { color: #ef4444; }
                .value.warning { color: #f59e0b; }
                .actions {
                    display: flex;
                    gap: 10px;
                }
                .btn-primary, .btn-secondary {
                    padding: 12px 24px;
                    border: none;
                    border-radius: 6px;
                    cursor: pointer;
                    font-size: 14px;
                    font-weight: 500;
                }
                .btn-primary {
                    background: #3b82f6;
                    color: white;
                }
                .btn-primary:hover {
                    background: #2563eb;
                }
                .btn-secondary {
                    background: #f3f4f6;
                    color: #374151;
                }
                .btn-secondary:hover {
                    background: #e5e7eb;
                }
                .result-grid {
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
                    gap: 20px;
                }
                .result-section h4 {
                    color: #3b82f6;
                    border-bottom: 2px solid #3b82f6;
                    padding-bottom: 8px;
                }
                .result-section p {
                    margin: 8px 0;
                    color: #666;
                }
                .loading, .error {
                    text-align: center;
                    padding: 40px;
                    font-size: 18px;
                }
                .error {
                    color: #ef4444;
                }
            `}</style>
        </div>
    );
}

export default BenchmarkDashboard;
