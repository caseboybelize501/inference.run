import React, { useState, useEffect } from 'react';

function MemoryDashboard() {
    const [memoryData, setMemoryData] = useState(null);
    const [loading, setLoading] = useState(true);
    const [selectedLayer, setSelectedLayer] = useState('all');

    useEffect(() => {
        fetchMemoryData();
    }, []);

    const fetchMemoryData = async () => {
        try {
            const [configs, models, quants, meta] = await Promise.all([
                fetch('/api/memory/configs').then(r => r.json()),
                fetch('/api/memory/models').then(r => r.json()),
                fetch('/api/memory/quants').then(r => r.json()),
                fetch('/api/memory/meta').then(r => r.json())
            ]);
            
            setMemoryData({
                configs: configs,
                models: models,
                quants: quants,
                meta: meta
            });
            setLoading(false);
        } catch (err) {
            console.error('Failed to fetch memory data:', err);
            setLoading(false);
        }
    };

    if (loading) return <div className="loading">Loading memory dashboard...</div>;

    return (
        <div className="memory-dashboard">
            <h1>🧠 Memory Dashboard</h1>

            <div className="layer-tabs">
                <button
                    className={selectedLayer === 'all' ? 'active' : ''}
                    onClick={() => setSelectedLayer('all')}
                >
                    Overview
                </button>
                <button
                    className={selectedLayer === 'configs' ? 'active' : ''}
                    onClick={() => setSelectedLayer('configs')}
                >
                    Config Performance
                </button>
                <button
                    className={selectedLayer === 'models' ? 'active' : ''}
                    onClick={() => setSelectedLayer('models')}
                >
                    Model Graph
                </button>
                <button
                    className={selectedLayer === 'quants' ? 'active' : ''}
                    onClick={() => setSelectedLayer('quants')}
                >
                    Quant Outcomes
                </button>
                <button
                    className={selectedLayer === 'meta' ? 'active' : ''}
                    onClick={() => setSelectedLayer('meta')}
                >
                    Meta-Learning
                </button>
            </div>

            {memoryData && (
                <>
                    {selectedLayer === 'all' && (
                        <div className="overview">
                            <div className="overview-grid">
                                <MemoryCard
                                    title="Config Performance Store"
                                    icon="📊"
                                    value={memoryData.configs.total_entries}
                                    label="Stored configurations"
                                    color="#3b82f6"
                                    details={memoryData.configs.by_model_family}
                                />
                                <MemoryCard
                                    title="Model Architecture Graph"
                                    icon="🕸️"
                                    value={memoryData.models.total_nodes}
                                    label="Nodes in graph"
                                    color="#8b5cf6"
                                    subtitle={`${memoryData.models.total_edges} edges`}
                                />
                                <MemoryCard
                                    title="Quantization Library"
                                    icon="📈"
                                    value={memoryData.quants.total_outcomes}
                                    label="Recorded outcomes"
                                    color="#f59e0b"
                                    subtitle={`${memoryData.quants.coherence_issues} coherence issues`}
                                />
                                <MemoryCard
                                    title="Meta-Learning Index"
                                    icon="🤖"
                                    value={memoryData.meta.total_samples}
                                    label="Training samples"
                                    color="#22c55e"
                                    subtitle={`Avg: ${memoryData.meta.avg_decode_tps} tok/s`}
                                />
                            </div>

                            <div className="memory-architecture card">
                                <h2>4-Layer Memory Architecture</h2>
                                <div className="architecture-diagram">
                                    <div className="layer layer-1">
                                        <div className="layer-icon">📊</div>
                                        <div className="layer-content">
                                            <h4>Layer 1: Config Performance</h4>
                                            <p>Stores benchmark results indexed by hardware, model, and configuration</p>
                                            <p className="stat">{memoryData.configs.total_entries} entries</p>
                                        </div>
                                    </div>
                                    <div className="connector">↓</div>
                                    <div className="layer layer-2">
                                        <div className="layer-icon">🕸️</div>
                                        <div className="layer-content">
                                            <h4>Layer 2: Model Architecture Graph</h4>
                                            <p>Graph relationships between models, backends, kernels, and outcomes</p>
                                            <p className="stat">{memoryData.models.total_nodes} nodes, {memoryData.models.total_edges} edges</p>
                                        </div>
                                    </div>
                                    <div className="connector">↓</div>
                                    <div className="layer layer-3">
                                        <div className="layer-icon">📈</div>
                                        <div className="layer-content">
                                            <h4>Layer 3: Quantization Outcomes</h4>
                                            <p>Records PPL deltas, coherence issues, and VRAM savings per quantization</p>
                                            <p className="stat">{memoryData.quants.total_outcomes} outcomes</p>
                                        </div>
                                    </div>
                                    <div className="connector">↓</div>
                                    <div className="layer layer-4">
                                        <div className="layer-icon">🤖</div>
                                        <div className="layer-content">
                                            <h4>Layer 4: Meta-Learning</h4>
                                            <p>ML-based predictions using accumulated knowledge for recommendations</p>
                                            <p className="stat">{memoryData.meta.total_samples} samples</p>
                                        </div>
                                    </div>
                                </div>
                            </div>
                        </div>
                    )}

                    {selectedLayer === 'configs' && (
                        <div className="layer-detail card">
                            <h2>Config Performance Store</h2>
                            <p className="description">
                                Stores configuration performance data for quick lookup. Query by GPU, model family,
                                and context length to find optimal configurations.
                            </p>
                            <div className="detail-stats">
                                <div className="detail-stat">
                                    <span className="value">{memoryData.configs.total_entries}</span>
                                    <span className="label">Total Entries</span>
                                </div>
                            </div>
                            {memoryData.configs.by_model_family && (
                                <div className="breakdown">
                                    <h3>Entries by Model Family</h3>
                                    {Object.entries(memoryData.configs.by_model_family).map(([family, count]) => (
                                        <div key={family} className="breakdown-bar">
                                            <span className="name">{family}</span>
                                            <div className="bar-container">
                                                <div
                                                    className="bar"
                                                    style={{
                                                        width: `${(count / memoryData.configs.total_entries) * 100}%`,
                                                        background: '#3b82f6'
                                                    }}
                                                />
                                            </div>
                                            <span className="count">{count}</span>
                                        </div>
                                    ))}
                                </div>
                            )}
                        </div>
                    )}

                    {selectedLayer === 'models' && (
                        <div className="layer-detail card">
                            <h2>Model Architecture Graph</h2>
                            <p className="description">
                                Neo4j-style graph storing relationships between model architectures, backends,
                                kernels, and performance outcomes.
                            </p>
                            <div className="detail-stats">
                                <div className="detail-stat">
                                    <span className="value">{memoryData.models.total_nodes}</span>
                                    <span className="label">Nodes</span>
                                </div>
                                <div className="detail-stat">
                                    <span className="value">{memoryData.models.total_edges}</span>
                                    <span className="label">Edges</span>
                                </div>
                            </div>
                            {memoryData.models.by_type && (
                                <div className="breakdown">
                                    <h3>Nodes by Type</h3>
                                    {Object.entries(memoryData.models.by_type).map(([type, count]) => (
                                        <div key={type} className="breakdown-bar">
                                            <span className="name">{type}</span>
                                            <div className="bar-container">
                                                <div
                                                    className="bar"
                                                    style={{
                                                        width: `${(count / memoryData.models.total_nodes) * 100}%`,
                                                        background: '#8b5cf6'
                                                    }}
                                                />
                                            </div>
                                            <span className="count">{count}</span>
                                        </div>
                                    ))}
                                </div>
                            )}
                        </div>
                    )}

                    {selectedLayer === 'quants' && (
                        <div className="layer-detail card">
                            <h2>Quantization Outcome Library</h2>
                            <p className="description">
                                Records quantization outcomes including perplexity deltas, coherence degradation,
                                and VRAM savings. Used to avoid quantization levels that cause quality issues.
                            </p>
                            <div className="detail-stats">
                                <div className="detail-stat">
                                    <span className="value">{memoryData.quants.total_outcomes}</span>
                                    <span className="label">Total Outcomes</span>
                                </div>
                                <div className="detail-stat warning">
                                    <span className="value">{memoryData.quants.coherence_issues}</span>
                                    <span className="label">Coherence Issues</span>
                                </div>
                            </div>
                            {memoryData.quants.by_model_family && (
                                <div className="breakdown">
                                    <h3>Outcomes by Model Family</h3>
                                    {Object.entries(memoryData.quants.by_model_family).map(([family, count]) => (
                                        <div key={family} className="breakdown-bar">
                                            <span className="name">{family}</span>
                                            <div className="bar-container">
                                                <div
                                                    className="bar"
                                                    style={{
                                                        width: `${(count / memoryData.quants.total_outcomes) * 100}%`,
                                                        background: '#f59e0b'
                                                    }}
                                                />
                                            </div>
                                            <span className="count">{count}</span>
                                        </div>
                                    ))}
                                </div>
                            )}
                        </div>
                    )}

                    {selectedLayer === 'meta' && (
                        <div className="layer-detail card">
                            <h2>Meta-Learning Index</h2>
                            <p className="description">
                                sklearn-based meta-learner that predicts throughput for unseen configurations
                                based on accumulated training data.
                            </p>
                            <div className="detail-stats">
                                <div className="detail-stat">
                                    <span className="value">{memoryData.meta.total_samples}</span>
                                    <span className="label">Training Samples</span>
                                </div>
                                <div className="detail-stat">
                                    <span className="value">{memoryData.meta.avg_decode_tps}</span>
                                    <span className="label">Avg Decode TPS</span>
                                </div>
                            </div>
                            {memoryData.meta.by_gpu && (
                                <div className="breakdown">
                                    <h3>Samples by GPU</h3>
                                    {Object.entries(memoryData.meta.by_gpu).map(([gpu, count]) => (
                                        <div key={gpu} className="breakdown-bar">
                                            <span className="name">{gpu}</span>
                                            <div className="bar-container">
                                                <div
                                                    className="bar"
                                                    style={{
                                                        width: `${(count / memoryData.meta.total_samples) * 100}%`,
                                                        background: '#22c55e'
                                                    }}
                                                />
                                            </div>
                                            <span className="count">{count}</span>
                                        </div>
                                    ))}
                                </div>
                            )}
                        </div>
                    )}
                </>
            )}

            <style jsx>{`
                .memory-dashboard {
                    padding: 20px;
                    max-width: 1200px;
                    margin: 0 auto;
                }
                h1 {
                    color: #333;
                    margin-bottom: 20px;
                }
                .loading {
                    text-align: center;
                    padding: 40px;
                }
                .layer-tabs {
                    display: flex;
                    gap: 5px;
                    margin-bottom: 20px;
                    flex-wrap: wrap;
                }
                .layer-tabs button {
                    padding: 10px 20px;
                    border: 1px solid #ddd;
                    background: white;
                    border-radius: 6px;
                    cursor: pointer;
                    font-size: 14px;
                }
                .layer-tabs button.active {
                    background: #3b82f6;
                    color: white;
                    border-color: #3b82f6;
                }
                .card {
                    background: #fff;
                    border-radius: 8px;
                    padding: 20px;
                    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                }
                .overview-grid {
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
                    gap: 20px;
                    margin-bottom: 20px;
                }
                .memory-architecture {
                    margin-top: 20px;
                }
                .memory-architecture h2 {
                    margin-bottom: 20px;
                }
                .architecture-diagram {
                    display: flex;
                    flex-direction: column;
                    gap: 10px;
                }
                .layer {
                    display: flex;
                    align-items: center;
                    gap: 20px;
                    padding: 20px;
                    background: #f9fafb;
                    border-radius: 8px;
                    border-left: 4px solid #3b82f6;
                }
                .layer-1 { border-color: #3b82f6; }
                .layer-2 { border-color: #8b5cf6; }
                .layer-3 { border-color: #f59e0b; }
                .layer-4 { border-color: #22c55e; }
                .layer-icon {
                    font-size: 32px;
                }
                .layer-content h4 {
                    margin: 0 0 8px 0;
                    color: #333;
                }
                .layer-content p {
                    margin: 4px 0;
                    color: #666;
                    font-size: 14px;
                }
                .layer-content .stat {
                    font-weight: bold;
                    color: #333;
                }
                .connector {
                    text-align: center;
                    color: #999;
                    font-size: 20px;
                }
                .layer-detail h2 {
                    margin-bottom: 10px;
                }
                .description {
                    color: #666;
                    margin-bottom: 20px;
                }
                .detail-stats {
                    display: flex;
                    gap: 30px;
                    margin-bottom: 30px;
                }
                .detail-stat {
                    text-align: center;
                }
                .detail-stat .value {
                    display: block;
                    font-size: 48px;
                    font-weight: bold;
                    color: #3b82f6;
                }
                .detail-stat.warning .value {
                    color: #f59e0b;
                }
                .detail-stat .label {
                    color: #666;
                    font-size: 14px;
                }
                .breakdown h3 {
                    margin-bottom: 15px;
                    color: #333;
                }
                .breakdown-bar {
                    display: flex;
                    align-items: center;
                    gap: 15px;
                    margin-bottom: 10px;
                }
                .breakdown-bar .name {
                    width: 120px;
                    font-size: 14px;
                    color: #666;
                }
                .bar-container {
                    flex: 1;
                    height: 24px;
                    background: #f3f4f6;
                    border-radius: 4px;
                    overflow: hidden;
                }
                .bar {
                    height: 100%;
                    border-radius: 4px;
                    transition: width 0.3s ease;
                }
                .breakdown-bar .count {
                    width: 40px;
                    text-align: right;
                    font-weight: bold;
                    color: #333;
                }
            `}</style>
        </div>
    );
}

function MemoryCard({ title, icon, value, label, color, details, subtitle }) {
    return (
        <div className="memory-card" style={{ borderLeftColor: color }}>
            <div className="card-header">
                <span className="icon">{icon}</span>
                <h3>{title}</h3>
            </div>
            <p className="value" style={{ color }}>{value}</p>
            <p className="label">{label}</p>
            {subtitle && <p className="subtitle">{subtitle}</p>}
            {details && (
                <div className="details">
                    {Object.entries(details).map(([key, val]) => (
                        <div key={key} className="detail-item">
                            <span>{key}</span>
                            <span>{val}</span>
                        </div>
                    ))}
                </div>
            )}
            <style jsx>{`
                .memory-card {
                    background: #fff;
                    border-radius: 8px;
                    padding: 20px;
                    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
                    border-left: 4px solid #3b82f6;
                }
                .card-header {
                    display: flex;
                    align-items: center;
                    gap: 10px;
                    margin-bottom: 15px;
                }
                .card-header .icon {
                    font-size: 24px;
                }
                .card-header h3 {
                    margin: 0;
                    font-size: 14px;
                    color: #666;
                }
                .value {
                    font-size: 36px;
                    font-weight: bold;
                    margin: 10px 0;
                }
                .label {
                    color: #666;
                    font-size: 13px;
                }
                .subtitle {
                    color: #999;
                    font-size: 12px;
                    margin-top: 5px;
                }
                .details {
                    margin-top: 15px;
                    border-top: 1px solid #eee;
                    padding-top: 10px;
                }
                .detail-item {
                    display: flex;
                    justify-content: space-between;
                    padding: 5px 0;
                    font-size: 13px;
                }
            `}</style>
        </div>
    );
}

export default MemoryDashboard;
