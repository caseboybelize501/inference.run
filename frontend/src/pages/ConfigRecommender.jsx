import React, { useState, useEffect } from 'react';

function ConfigRecommender() {
    const [recommendation, setRecommendation] = useState(null);
    const [memoryStats, setMemoryStats] = useState(null);
    const [loading, setLoading] = useState(false);
    const [params, setParams] = useState({
        gpu: 'RTX 4090',
        model_family: 'llama',
        param_count_b: 70,
        context_len: 8192
    });

    useEffect(() => {
        fetchMemoryStats();
    }, []);

    const fetchMemoryStats = async () => {
        try {
            const [configs, models, quants, meta] = await Promise.all([
                fetch('/api/memory/configs').then(r => r.json()),
                fetch('/api/memory/models').then(r => r.json()),
                fetch('/api/memory/quants').then(r => r.json()),
                fetch('/api/memory/meta').then(r => r.json())
            ]);
            setMemoryStats({ configs, models, quants, meta });
        } catch (err) {
            console.error('Failed to fetch memory stats:', err);
        }
    };

    const getRecommendation = async () => {
        setLoading(true);
        try {
            const queryParams = new URLSearchParams(params).toString();
            const response = await fetch(`/api/memory/recommend?${queryParams}`);
            const data = await response.json();
            setRecommendation(data);
        } catch (err) {
            console.error('Failed to get recommendation:', err);
        } finally {
            setLoading(false);
        }
    };

    return (
        <div className="config-recommender">
            <h1>🎯 Configuration Recommender</h1>

            <div className="input-section card">
                <h2>Query Parameters</h2>
                <div className="input-grid">
                    <div className="input-group">
                        <label>GPU</label>
                        <select
                            value={params.gpu}
                            onChange={(e) => setParams({...params, gpu: e.target.value})}
                        >
                            <option value="RTX 4090">RTX 4090 (24GB)</option>
                            <option value="RTX 4090 Ti">RTX 4090 Ti (32GB)</option>
                            <option value="RTX 3090">RTX 3090 (24GB)</option>
                            <option value="RTX 4080">RTX 4080 (16GB)</option>
                            <option value="RX 7900 XTX">RX 7900 XTX (24GB)</option>
                        </select>
                    </div>
                    <div className="input-group">
                        <label>Model Family</label>
                        <select
                            value={params.model_family}
                            onChange={(e) => setParams({...params, model_family: e.target.value})}
                        >
                            <option value="llama">Llama / Llama-2 / Llama-3</option>
                            <option value="mistral">Mistral</option>
                            <option value="mixtral">Mixtral</option>
                            <option value="qwen">Qwen</option>
                            <option value="gemma">Gemma</option>
                            <option value="phi">Phi</option>
                            <option value="yi">Yi</option>
                        </select>
                    </div>
                    <div className="input-group">
                        <label>Parameter Count (B)</label>
                        <select
                            value={params.param_count_b}
                            onChange={(e) => setParams({...params, param_count_b: parseFloat(e.target.value)})}
                        >
                            <option value={1}>1B</option>
                            <option value={3}>3B</option>
                            <option value={7}>7B</option>
                            <option value={8}>8B</option>
                            <option value={13}>13B</option>
                            <option value={14}>14B</option>
                            <option value={22}>22B</option>
                            <option value={34}>34B</option>
                            <option value={45}>45B</option>
                            <option value={70}>70B</option>
                            <option value={72}>72B</option>
                        </select>
                    </div>
                    <div className="input-group">
                        <label>Context Length</label>
                        <select
                            value={params.context_len}
                            onChange={(e) => setParams({...params, context_len: parseInt(e.target.value)})}
                        >
                            <option value={4096}>4,096</option>
                            <option value={8192}>8,192</option>
                            <option value={16384}>16,384</option>
                            <option value={32768}>32,768</option>
                            <option value={65536}>65,536</option>
                            <option value={131072}>131,072</option>
                        </select>
                    </div>
                    <button onClick={getRecommendation} className="btn-primary" disabled={loading}>
                        {loading ? 'Analyzing...' : 'Get Recommendation'}
                    </button>
                </div>
            </div>

            {recommendation && (
                <div className="recommendation card">
                    <h2>Recommended Configuration</h2>
                    <div className="rec-grid">
                        <div className="rec-item primary">
                            <h4>Quantization</h4>
                            <p className="value large">{recommendation.recommended_quant}</p>
                            <p className="detail">Recommended quantization level</p>
                        </div>
                        <div className="rec-item">
                            <h4>Backend</h4>
                            <p className="value">{recommendation.recommended_backend}</p>
                            <p className="detail">Inference engine</p>
                        </div>
                        <div className="rec-item">
                            <h4>Kernel</h4>
                            <p className="value">{recommendation.recommended_kernel}</p>
                            <p className="detail">Attention kernel</p>
                        </div>
                        <div className="rec-item">
                            <h4>Predicted Throughput</h4>
                            <p className="value large">{recommendation.predicted_decode_tps} <span className="unit">tok/s</span></p>
                            <p className="detail">Estimated decode speed</p>
                        </div>
                        <div className="rec-item">
                            <h4>Confidence</h4>
                            <p className="value">{(recommendation.confidence * 100).toFixed(0)}%</p>
                            <p className="detail">Based on {recommendation.similar_configs_found} similar configs</p>
                        </div>
                        <div className="rec-item">
                            <h4>Safe Quants</h4>
                            <p className="value small">{recommendation.coherence_safe_quants?.join(', ') || 'N/A'}</p>
                            <p className="detail">Coherence-safe quantization levels</p>
                        </div>
                    </div>
                </div>
            )}

            {memoryStats && (
                <div className="memory-stats">
                    <div className="stat-card card">
                        <h3>📊 Config Performance Store</h3>
                        <p className="stat-value">{memoryStats.configs.total_entries}</p>
                        <p className="stat-label">Stored configurations</p>
                        {memoryStats.configs.by_model_family && (
                            <div className="breakdown">
                                {Object.entries(memoryStats.configs.by_model_family).map(([family, count]) => (
                                    <div key={family} className="breakdown-item">
                                        <span>{family}</span>
                                        <span>{count}</span>
                                    </div>
                                ))}
                            </div>
                        )}
                    </div>

                    <div className="stat-card card">
                        <h3>🧠 Model Architecture Graph</h3>
                        <p className="stat-value">{memoryStats.models.total_nodes}</p>
                        <p className="stat-label">Nodes in graph</p>
                        <p className="stat-detail">{memoryStats.models.total_edges} edges</p>
                    </div>

                    <div className="stat-card card">
                        <h3>📈 Quantization Outcome Library</h3>
                        <p className="stat-value">{memoryStats.quants.total_outcomes}</p>
                        <p className="stat-label">Recorded outcomes</p>
                        <p className="stat-detail">{memoryStats.quants.coherence_issues} coherence issues tracked</p>
                    </div>

                    <div className="stat-card card">
                        <h3>🤖 Meta-Learning Index</h3>
                        <p className="stat-value">{memoryStats.meta.total_samples}</p>
                        <p className="stat-label">Training samples</p>
                        <p className="stat-detail">Avg: {memoryStats.meta.avg_decode_tps} tok/s</p>
                        {memoryStats.meta.by_gpu && (
                            <div className="breakdown">
                                {Object.entries(memoryStats.meta.by_gpu).map(([gpu, count]) => (
                                    <div key={gpu} className="breakdown-item">
                                        <span>{gpu}</span>
                                        <span>{count}</span>
                                    </div>
                                ))}
                            </div>
                        )}
                    </div>
                </div>
            )}

            <style jsx>{`
                .config-recommender {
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
                    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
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
                .input-group select {
                    padding: 10px;
                    border: 1px solid #ddd;
                    border-radius: 6px;
                    font-size: 14px;
                    background: white;
                }
                .btn-primary {
                    background: #3b82f6;
                    color: white;
                    padding: 12px 24px;
                    border: none;
                    border-radius: 6px;
                    cursor: pointer;
                    font-weight: 500;
                    font-size: 14px;
                }
                .btn-primary:hover {
                    background: #2563eb;
                }
                .btn-primary:disabled {
                    background: #9ca3af;
                    cursor: not-allowed;
                }
                .rec-grid {
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
                    gap: 20px;
                }
                .rec-item {
                    text-align: center;
                    padding: 20px;
                    background: #f9fafb;
                    border-radius: 8px;
                    border-left: 4px solid #3b82f6;
                }
                .rec-item.primary {
                    background: linear-gradient(135deg, #3b82f6, #1d4ed8);
                    color: white;
                }
                .rec-item.primary h4,
                .rec-item.primary .detail {
                    color: rgba(255,255,255,0.8);
                }
                .rec-item h4 {
                    color: #666;
                    font-size: 12px;
                    text-transform: uppercase;
                    margin-bottom: 10px;
                }
                .rec-item .value {
                    font-size: 24px;
                    font-weight: bold;
                    color: #333;
                }
                .rec-item .value.large {
                    font-size: 32px;
                }
                .rec-item .value.small {
                    font-size: 14px;
                }
                .rec-item .unit {
                    font-size: 14px;
                    font-weight: normal;
                }
                .rec-item .detail {
                    font-size: 12px;
                    color: #666;
                    margin-top: 5px;
                }
                .memory-stats {
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
                    gap: 20px;
                }
                .stat-card {
                    text-align: center;
                }
                .stat-card h3 {
                    color: #333;
                    font-size: 16px;
                    margin-bottom: 15px;
                }
                .stat-value {
                    font-size: 48px;
                    font-weight: bold;
                    color: #3b82f6;
                    margin: 10px 0;
                }
                .stat-label {
                    font-size: 14px;
                    color: #666;
                }
                .stat-detail {
                    font-size: 12px;
                    color: #999;
                    margin-top: 5px;
                }
                .breakdown {
                    margin-top: 15px;
                    text-align: left;
                }
                .breakdown-item {
                    display: flex;
                    justify-content: space-between;
                    padding: 8px 12px;
                    background: #f9fafb;
                    border-radius: 4px;
                    margin-top: 5px;
                    font-size: 13px;
                }
            `}</style>
        </div>
    );
}

export default ConfigRecommender;
