import React, { useState, useEffect } from 'react';

function ThroughputHistory() {
    const [history, setHistory] = useState([]);
    const [stats, setStats] = useState(null);
    const [loading, setLoading] = useState(true);
    const [timeRange, setTimeRange] = useState('24h');

    useEffect(() => {
        fetchHistory();
    }, [timeRange]);

    const fetchHistory = async () => {
        try {
            // In production, would fetch actual history from backend
            // For now, generate mock data based on meta-learner stats
            const response = await fetch('/api/memory/meta');
            const data = await response.json();
            setStats(data);
            
            // Generate mock history from training data
            const mockHistory = generateMockHistory(data);
            setHistory(mockHistory);
            setLoading(false);
        } catch (err) {
            console.error('Failed to fetch history:', err);
            setLoading(false);
        }
    };

    const generateMockHistory = (stats) => {
        // Generate mock throughput history
        const now = Date.now();
        const points = [];
        const baseTps = stats?.avg_decode_tps || 50;
        
        for (let i = 24; i >= 0; i--) {
            const timestamp = now - (i * 3600000);
            const tps = baseTps + (Math.random() - 0.5) * 20;
            points.push({
                timestamp: new Date(timestamp).toISOString(),
                decode_tps: Math.round(tps * 10) / 10,
                prefill_tps: Math.round(tps * 5 * 10) / 10,
                gpu_util: Math.round(60 + Math.random() * 30)
            });
        }
        return points;
    };

    const getMinMax = (data, key) => {
        if (!data.length) return { min: 0, max: 100 };
        const values = data.map(d => d[key]);
        return {
            min: Math.min(...values),
            max: Math.max(...values)
        };
    };

    const decodeRange = getMinMax(history, 'decode_tps');
    const prefillRange = getMinMax(history, 'prefill_tps');

    return (
        <div className="throughput-history">
            <h1>📈 Throughput History</h1>

            <div className="controls card">
                <div className="time-range">
                    <button
                        className={timeRange === '1h' ? 'active' : ''}
                        onClick={() => setTimeRange('1h')}
                    >
                        1H
                    </button>
                    <button
                        className={timeRange === '24h' ? 'active' : ''}
                        onClick={() => setTimeRange('24h')}
                    >
                        24H
                    </button>
                    <button
                        className={timeRange === '7d' ? 'active' : ''}
                        onClick={() => setTimeRange('7d')}
                    >
                        7D
                    </button>
                    <button
                        className={timeRange === '30d' ? 'active' : ''}
                        onClick={() => setTimeRange('30d')}
                    >
                        30D
                    </button>
                </div>
                <button onClick={fetchHistory} className="btn-refresh">
                    🔄 Refresh
                </button>
            </div>

            {loading ? (
                <div className="loading">Loading history...</div>
            ) : (
                <>
                    <div className="chart-container card">
                        <h2>Decode Throughput Over Time</h2>
                        <div className="chart">
                            <div className="y-axis">
                                <span>{Math.round(decodeRange.max)}</span>
                                <span>{Math.round((decodeRange.max + decodeRange.min) / 2)}</span>
                                <span>{Math.round(decodeRange.min)}</span>
                            </div>
                            <div className="chart-area">
                                <svg viewBox="0 0 100 50" preserveAspectRatio="none">
                                    <defs>
                                        <linearGradient id="decodeGradient" x1="0%" y1="0%" x2="0%" y2="100%">
                                            <stop offset="0%" style={{ stopColor: '#3b82f6', stopOpacity: 0.8 }} />
                                            <stop offset="100%" style={{ stopColor: '#3b82f6', stopOpacity: 0.1 }} />
                                        </linearGradient>
                                    </defs>
                                    <path
                                        d={generatePath(history, 'decode_tps', decodeRange)}
                                        fill="url(#decodeGradient)"
                                        stroke="#3b82f6"
                                        strokeWidth="0.5"
                                    />
                                </svg>
                                <div className="chart-overlay">
                                    <div className="current-value">
                                        {history.length > 0 && (
                                            <>
                                                <span className="label">Current</span>
                                                <span className="value">{history[history.length - 1].decode_tps} tok/s</span>
                                            </>
                                        )}
                                    </div>
                                </div>
                            </div>
                        </div>
                    </div>

                    <div className="chart-container card">
                        <h2>Prefill Throughput Over Time</h2>
                        <div className="chart">
                            <div className="y-axis">
                                <span>{Math.round(prefillRange.max)}</span>
                                <span>{Math.round((prefillRange.max + prefillRange.min) / 2)}</span>
                                <span>{Math.round(prefillRange.min)}</span>
                            </div>
                            <div className="chart-area">
                                <svg viewBox="0 0 100 50" preserveAspectRatio="none">
                                    <defs>
                                        <linearGradient id="prefillGradient" x1="0%" y1="0%" x2="0%" y2="100%">
                                            <stop offset="0%" style={{ stopColor: '#8b5cf6', stopOpacity: 0.8 }} />
                                            <stop offset="100%" style={{ stopColor: '#8b5cf6', stopOpacity: 0.1 }} />
                                        </linearGradient>
                                    </defs>
                                    <path
                                        d={generatePath(history, 'prefill_tps', prefillRange)}
                                        fill="url(#prefillGradient)"
                                        stroke="#8b5cf6"
                                        strokeWidth="0.5"
                                    />
                                </svg>
                            </div>
                        </div>
                    </div>

                    <div className="stats-grid">
                        <div className="stat-card card">
                            <h3>Average Decode</h3>
                            <p className="stat-value">
                                {history.length > 0 
                                    ? (history.reduce((a, b) => a + b.decode_tps, 0) / history.length).toFixed(1)
                                    : 0
                                } <span className="unit">tok/s</span>
                            </p>
                        </div>
                        <div className="stat-card card">
                            <h3>Peak Decode</h3>
                            <p className="stat-value">
                                {history.length > 0 ? Math.max(...history.map(h => h.decode_tps)) : 0} <span className="unit">tok/s</span>
                            </p>
                        </div>
                        <div className="stat-card card">
                            <h3>Average Prefill</h3>
                            <p className="stat-value">
                                {history.length > 0 
                                    ? (history.reduce((a, b) => a + b.prefill_tps, 0) / history.length).toFixed(1)
                                    : 0
                                } <span className="unit">tok/s</span>
                            </p>
                        </div>
                        <div className="stat-card card">
                            <h3>Avg GPU Util</h3>
                            <p className="stat-value">
                                {history.length > 0 
                                    ? (history.reduce((a, b) => a + b.gpu_util, 0) / history.length).toFixed(0)
                                    : 0
                                } <span className="unit">%</span>
                            </p>
                        </div>
                    </div>

                    {stats && (
                        <div className="memory-stats card">
                            <h2>Learning System Statistics</h2>
                            <div className="stats-table">
                                <div className="table-row">
                                    <span className="label">Config Performance Entries</span>
                                    <span className="value">{stats.configs?.total_entries || 0}</span>
                                </div>
                                <div className="table-row">
                                    <span className="label">Model Graph Nodes</span>
                                    <span className="value">{stats.models?.total_nodes || 0}</span>
                                </div>
                                <div className="table-row">
                                    <span className="label">Quantization Outcomes</span>
                                    <span className="value">{stats.quants?.total_outcomes || 0}</span>
                                </div>
                                <div className="table-row">
                                    <span className="label">Meta-Learning Samples</span>
                                    <span className="value">{stats.meta?.total_samples || 0}</span>
                                </div>
                            </div>
                        </div>
                    )}
                </>
            )}

            <style jsx>{`
                .throughput-history {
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
                .controls {
                    display: flex;
                    justify-content: space-between;
                    align-items: center;
                }
                .time-range {
                    display: flex;
                    gap: 5px;
                }
                .time-range button {
                    padding: 8px 16px;
                    border: 1px solid #ddd;
                    background: white;
                    border-radius: 6px;
                    cursor: pointer;
                    font-size: 13px;
                }
                .time-range button.active {
                    background: #3b82f6;
                    color: white;
                    border-color: #3b82f6;
                }
                .btn-refresh {
                    padding: 8px 16px;
                    border: 1px solid #ddd;
                    background: white;
                    border-radius: 6px;
                    cursor: pointer;
                }
                .loading {
                    text-align: center;
                    padding: 40px;
                    color: #666;
                }
                .chart-container h2 {
                    font-size: 16px;
                    color: #333;
                    margin-bottom: 15px;
                }
                .chart {
                    display: flex;
                    height: 200px;
                }
                .y-axis {
                    width: 60px;
                    display: flex;
                    flex-direction: column;
                    justify-content: space-between;
                    color: #666;
                    font-size: 12px;
                    padding: 5px 0;
                }
                .chart-area {
                    flex: 1;
                    position: relative;
                }
                .chart-area svg {
                    width: 100%;
                    height: 100%;
                }
                .chart-overlay {
                    position: absolute;
                    top: 10px;
                    right: 10px;
                }
                .current-value {
                    background: rgba(59, 130, 246, 0.9);
                    color: white;
                    padding: 8px 12px;
                    border-radius: 6px;
                    text-align: center;
                }
                .current-value .label {
                    display: block;
                    font-size: 10px;
                    text-transform: uppercase;
                }
                .current-value .value {
                    font-size: 18px;
                    font-weight: bold;
                }
                .stats-grid {
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                    gap: 20px;
                }
                .stat-card {
                    text-align: center;
                }
                .stat-card h3 {
                    font-size: 14px;
                    color: #666;
                    margin-bottom: 10px;
                }
                .stat-value {
                    font-size: 32px;
                    font-weight: bold;
                    color: #3b82f6;
                }
                .stat-value .unit {
                    font-size: 14px;
                    color: #666;
                    font-weight: normal;
                }
                .memory-stats h2 {
                    font-size: 16px;
                    margin-bottom: 15px;
                }
                .stats-table {
                    display: flex;
                    flex-direction: column;
                    gap: 10px;
                }
                .table-row {
                    display: flex;
                    justify-content: space-between;
                    padding: 12px 15px;
                    background: #f9fafb;
                    border-radius: 6px;
                }
                .table-row .label {
                    color: #666;
                }
                .table-row .value {
                    font-weight: bold;
                    color: #333;
                }
            `}</style>
        </div>
    );
}

function generatePath(data, key, range) {
    if (!data.length) return '';
    
    const height = 50;
    const width = 100;
    const range_span = range.max - range.min || 1;
    
    const points = data.map((d, i) => {
        const x = (i / (data.length - 1)) * width;
        const y = height - ((d[key] - range.min) / range_span) * height;
        return `${x},${y}`;
    });
    
    // Create area path
    const areaPath = `M 0,50 L ${points.join(' L ')} L ${width},50 Z`;
    return areaPath;
}

export default ThroughputHistory;
