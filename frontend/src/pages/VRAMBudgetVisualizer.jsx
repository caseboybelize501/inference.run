import React, { useState, useEffect } from 'react';

function VRAMBudgetVisualizer() {
    const [vramData, setVramData] = useState(null);
    const [optimization, setOptimization] = useState(null);
    const [loading, setLoading] = useState(true);
    const [modelInput, setModelInput] = useState({
        model: '',
        context: 8192,
        workload: 'single_user'
    });

    useEffect(() => {
        fetchVRAMData();
    }, []);

    const fetchVRAMData = async () => {
        try {
            const response = await fetch('/api/gpu/status');
            const data = await response.json();
            setVramData(data);
            setLoading(false);
        } catch (err) {
            console.error('Failed to fetch VRAM data:', err);
            setLoading(false);
        }
    };

    const runOptimization = async () => {
        if (!modelInput.model) {
            alert('Please enter a model path');
            return;
        }

        try {
            const response = await fetch('/api/runtime/optimize', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(modelInput)
            });
            const data = await response.json();
            setOptimization(data);
        } catch (err) {
            console.error('Optimization failed:', err);
        }
    };

    const calculatePercent = (value, total) => {
        return Math.round((value / total) * 100);
    };

    if (loading) return <div className="loading">Loading VRAM data...</div>;

    return (
        <div className="vram-budget-visualizer">
            <h1>💾 VRAM Budget Visualizer</h1>

            <div className="input-section card">
                <h2>Model Configuration</h2>
                <div className="input-grid">
                    <div className="input-group">
                        <label>Model Path</label>
                        <input
                            type="text"
                            value={modelInput.model}
                            onChange={(e) => setModelInput({...modelInput, model: e.target.value})}
                            placeholder="./models/llama3-70b.gguf"
                        />
                    </div>
                    <div className="input-group">
                        <label>Context Length</label>
                        <select
                            value={modelInput.context}
                            onChange={(e) => setModelInput({...modelInput, context: parseInt(e.target.value)})}
                        >
                            <option value={4096}>4,096</option>
                            <option value={8192}>8,192</option>
                            <option value={16384}>16,384</option>
                            <option value={32768}>32,768</option>
                            <option value={65536}>65,536</option>
                            <option value={131072}>131,072</option>
                        </select>
                    </div>
                    <div className="input-group">
                        <label>Workload Type</label>
                        <select
                            value={modelInput.workload}
                            onChange={(e) => setModelInput({...modelInput, workload: e.target.value})}
                        >
                            <option value="single_user">Single User</option>
                            <option value="multi_user">Multi User</option>
                            <option value="batch">Batch Processing</option>
                            <option value="production">Production</option>
                        </select>
                    </div>
                    <button onClick={runOptimization} className="btn-primary">
                        Calculate VRAM Budget
                    </button>
                </div>
            </div>

            {vramData && (
                <div className="gpu-status card">
                    <h2>GPU Status: {vramData.name}</h2>
                    <div className="vram-bar-container">
                        <div className="vram-bar">
                            <div
                                className="vram-used"
                                style={{ width: `${calculatePercent(vramData.memory_used_gb, vramData.memory_total_gb)}%` }}
                            >
                                {vramData.memory_used_gb} GB Used
                            </div>
                            <div
                                className="vram-free"
                                style={{ width: `${calculatePercent(vramData.memory_free_gb, vramData.memory_total_gb)}%` }}
                            >
                                {vramData.memory_free_gb} GB Free
                            </div>
                        </div>
                        <div className="vram-labels">
                            <span>Total: {vramData.memory_total_gb} GB</span>
                            <span>Bandwidth: {vramData.memory_bandwidth_gb_s} GB/s</span>
                            <span>PCIe: {vramData.pcie_bandwidth_gb_s} GB/s</span>
                        </div>
                    </div>
                    <div className="feature-support">
                        <span className={`feature ${vramData.bf16_support ? 'supported' : 'unsupported'}`}>
                            BF16: {vramData.bf16_support ? '✓' : '✗'}
                        </span>
                        <span className={`feature ${vramData.fp8_support ? 'supported' : 'unsupported'}`}>
                            FP8: {vramData.fp8_support ? '✓' : '✗'}
                        </span>
                        <span className="feature">
                            Compute Cap: {vramData.compute_capability}
                        </span>
                    </div>
                </div>
            )}

            {optimization && (
                <div className="optimization-results">
                    <div className="vram-breakdown card">
                        <h2>VRAM Breakdown</h2>
                        <div className="vram-segments">
                            <div className="segment model">
                                <div className="segment-bar" style={{ width: `${calculatePercent(optimization.vram_budget.model_vram_gb, vramData.memory_total_gb)}%` }}></div>
                                <span className="segment-label">Model: {optimization.vram_budget.model_vram_gb} GB</span>
                            </div>
                            <div className="segment kv-cache">
                                <div className="segment-bar" style={{ width: `${calculatePercent(optimization.vram_budget.kv_cache_vram_gb, vramData.memory_total_gb)}%` }}></div>
                                <span className="segment-label">KV Cache: {optimization.vram_budget.kv_cache_vram_gb} GB</span>
                            </div>
                            <div className="segment overhead">
                                <div className="segment-bar" style={{ width: `${calculatePercent(optimization.vram_budget.overhead_gb, vramData.memory_total_gb)}%` }}></div>
                                <span className="segment-label">Overhead: {optimization.vram_budget.overhead_gb} GB</span>
                            </div>
                            <div className="segment headroom">
                                <div className="segment-bar" style={{ width: `${calculatePercent(optimization.vram_budget.headroom_gb, vramData.memory_total_gb)}%` }}></div>
                                <span className="segment-label">Headroom: {optimization.vram_budget.headroom_gb} GB</span>
                            </div>
                        </div>
                        <div className={`fits-status ${optimization.vram_budget.fits ? 'fits' : 'no-fit'}`}>
                            {optimization.vram_budget.fits ? '✓ Fits in VRAM' : '✗ Does not fit - CPU offload recommended'}
                        </div>
                        {optimization.vram_budget.cpu_offload_recommended && (
                            <div className="offload-warning">
                                ⚠️ CPU offload recommended for long contexts
                            </div>
                        )}
                    </div>

                    <div className="config-summary card">
                        <h2>Recommended Configuration</h2>
                        <div className="config-grid">
                            <div className="config-item">
                                <h4>Quantization</h4>
                                <p className="value">{optimization.quant_selection.quant_level}</p>
                                <p className="detail">{optimization.quant_selection.quant_format} format</p>
                            </div>
                            <div className="config-item">
                                <h4>Attention Kernel</h4>
                                <p className="value">{optimization.kernel_selection.attention_kernel}</p>
                                <p className="detail">
                                    {optimization.kernel_selection.chunked_prefill ? `Chunked: ${optimization.kernel_selection.chunk_size}` : 'No chunking'}
                                </p>
                            </div>
                            <div className="config-item">
                                <h4>Runtime Backend</h4>
                                <p className="value">{optimization.runtime_selection.backend}</p>
                                <p className="detail">KV: {optimization.runtime_selection.kv_cache_dtype}</p>
                            </div>
                            <div className="config-item">
                                <h4>Performance</h4>
                                <p className="value">{optimization.estimated_tps} tok/s</p>
                                <p className="detail">Confidence: {(optimization.confidence * 100).toFixed(0)}%</p>
                            </div>
                        </div>
                    </div>

                    {optimization.speculative && optimization.speculative.viable && (
                        <div className="speculative card">
                            <h2>🚀 Speculative Decoding</h2>
                            <div className="speculative-info">
                                <p><strong>Viable:</strong> Yes</p>
                                <p><strong>Draft Model:</strong> {optimization.speculative.draft_model}</p>
                                <p><strong>Acceptance Rate:</strong> {(optimization.speculative.acceptance_rate_estimated * 100).toFixed(0)}%</p>
                                <p><strong>Gamma:</strong> {optimization.speculative.gamma} tokens</p>
                                <p><strong>Expected Speedup:</strong> {optimization.speculative.speedup_factor}x</p>
                            </div>
                        </div>
                    )}
                </div>
            )}

            <style jsx>{`
                .vram-budget-visualizer {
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
                .input-grid {
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                    gap: 15px;
                    align-items: end;
                }
                .input-group {
                    display: flex;
                    flex-direction: column;
                }
                .input-group label {
                    font-size: 12px;
                    color: #666;
                    margin-bottom: 5px;
                    text-transform: uppercase;
                }
                .input-group input,
                .input-group select {
                    padding: 10px;
                    border: 1px solid #ddd;
                    border-radius: 6px;
                    font-size: 14px;
                }
                .btn-primary {
                    background: #3b82f6;
                    color: white;
                    padding: 12px 24px;
                    border: none;
                    border-radius: 6px;
                    cursor: pointer;
                    font-weight: 500;
                }
                .btn-primary:hover {
                    background: #2563eb;
                }
                .vram-bar-container {
                    margin: 20px 0;
                }
                .vram-bar {
                    display: flex;
                    height: 40px;
                    border-radius: 8px;
                    overflow: hidden;
                    background: #f3f4f6;
                }
                .vram-used {
                    background: linear-gradient(135deg, #3b82f6, #1d4ed8);
                    color: white;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    font-weight: bold;
                    transition: width 0.3s ease;
                }
                .vram-free {
                    background: #e5e7eb;
                    color: #666;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    transition: width 0.3s ease;
                }
                .vram-labels {
                    display: flex;
                    justify-content: space-between;
                    margin-top: 10px;
                    color: #666;
                    font-size: 14px;
                }
                .feature-support {
                    display: flex;
                    gap: 15px;
                    margin-top: 15px;
                }
                .feature {
                    padding: 5px 10px;
                    border-radius: 4px;
                    font-size: 13px;
                    background: #f3f4f6;
                }
                .feature.supported {
                    background: #dcfce7;
                    color: #166534;
                }
                .feature.unsupported {
                    background: #fee2e2;
                    color: #991b1b;
                }
                .vram-segments {
                    margin: 20px 0;
                }
                .segment {
                    display: flex;
                    align-items: center;
                    margin: 10px 0;
                }
                .segment-bar {
                    height: 24px;
                    border-radius: 4px;
                    min-width: 2px;
                }
                .segment.model .segment-bar { background: #3b82f6; }
                .segment.kv-cache .segment-bar { background: #8b5cf6; }
                .segment.overhead .segment-bar { background: #f59e0b; }
                .segment.headroom .segment-bar { background: #22c55e; }
                .segment-label {
                    margin-left: 10px;
                    font-size: 14px;
                    color: #666;
                    min-width: 150px;
                }
                .fits-status {
                    padding: 15px;
                    border-radius: 6px;
                    text-align: center;
                    font-weight: bold;
                    margin-top: 15px;
                }
                .fits-status.fits {
                    background: #dcfce7;
                    color: #166534;
                }
                .fits-status.no-fit {
                    background: #fee2e2;
                    color: #991b1b;
                }
                .offload-warning {
                    background: #fef3c7;
                    color: #92400e;
                    padding: 10px 15px;
                    border-radius: 6px;
                    margin-top: 10px;
                }
                .config-grid {
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                    gap: 20px;
                }
                .config-item {
                    text-align: center;
                    padding: 15px;
                    background: #f9fafb;
                    border-radius: 8px;
                }
                .config-item h4 {
                    color: #666;
                    font-size: 12px;
                    text-transform: uppercase;
                    margin-bottom: 10px;
                }
                .config-item .value {
                    font-size: 20px;
                    font-weight: bold;
                    color: #333;
                }
                .config-item .detail {
                    font-size: 12px;
                    color: #666;
                    margin-top: 5px;
                }
                .speculative-info {
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
                    gap: 15px;
                }
                .speculative-info p {
                    background: #f0f9ff;
                    padding: 10px;
                    border-radius: 6px;
                    margin: 0;
                }
                .loading {
                    text-align: center;
                    padding: 40px;
                }
            `}</style>
        </div>
    );
}

export default VRAMBudgetVisualizer;
