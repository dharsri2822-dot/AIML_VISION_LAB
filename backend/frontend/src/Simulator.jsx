import React, { useState, useEffect } from 'react';
import { Upload, FileSpreadsheet, Radio } from 'lucide-react';
import TopicLab from './TopicLab';

const API_BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000/api";


export default function Simulator({ selectedAlgo }) {
  const [tab, setTab] = useState("topic");
  const [imageSteps, setImageSteps] = useState([]);
  const [csvMetrics, setCsvMetrics] = useState(null);
  const [rowsCount, setRowsCount] = useState(0);
  const [liveData, setLiveData] = useState([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    setTab("topic");
  }, [selectedAlgo]);

  useEffect(() => {
    if (!isStreaming) return;
    const timer = setInterval(() => {
      const h = Math.floor(60 + Math.random() * 65);
      const s = Math.floor(91 + Math.random() * 9);
      const status = h > 105 || s < 94 ? "Abnormal Alert" : "Normal Sinus";
      setLiveData((prev) => [{ time: new Date().toLocaleTimeString(), h, s, status }, ...prev.slice(0, 5)]);
    }, 1500);
    return () => clearInterval(timer);
  }, [isStreaming]);

  const handleImageUpload = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    setLoading(true);
    const formData = new FormData();
    formData.append("file", file);
    formData.append("algorithm", selectedAlgo?.id || "svm");
    const res = await fetch(`${API_BASE}/simulate/image`, { method: "POST", body: formData });
    const data = await res.json();
    setImageSteps(data.steps || []);
    setLoading(false);
  };

  const handleCsvUpload = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    setLoading(true);
    const formData = new FormData();
    formData.append("file", file);
    formData.append("algorithm", selectedAlgo?.id || "svm");
    const res = await fetch(`${API_BASE}/simulate/csv`, { method: "POST", body: formData });
    const data = await res.json();
    setCsvMetrics(data.metrics);
    setRowsCount(data.rows_processed || 0);
    setLoading(false);
  };

  return (
    <div>
      <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', marginBottom: '20px' }}>
        <button onClick={() => setTab("topic")} style={{ padding: '8px 14px', borderRadius: '6px', background: tab === 'topic' ? '#38bdf8' : '#334155', color: tab === 'topic' ? '#000' : '#fff', border: 'none', cursor: 'pointer', fontWeight: 'bold' }}>
          1. Topic Interactive Lab
        </button>
        <button onClick={() => setTab("image")} style={{ padding: '8px 14px', borderRadius: '6px', background: tab === 'image' ? '#38bdf8' : '#334155', color: tab === 'image' ? '#000' : '#fff', border: 'none', cursor: 'pointer' }}>
          2. Medical Image Input
        </button>
        <button onClick={() => setTab("csv")} style={{ padding: '8px 14px', borderRadius: '6px', background: tab === 'csv' ? '#38bdf8' : '#334155', color: tab === 'csv' ? '#000' : '#fff', border: 'none', cursor: 'pointer' }}>
          3. CSV Dataset Upload
        </button>
        <button onClick={() => setTab("live")} style={{ padding: '8px 14px', borderRadius: '6px', background: tab === 'live' ? '#38bdf8' : '#334155', color: tab === 'live' ? '#000' : '#fff', border: 'none', cursor: 'pointer' }}>
          4. Live Vital Stream
        </button>
      </div>

      {tab === "topic" && <TopicLab selectedAlgo={selectedAlgo} />}

      {tab === "image" && (
        <div>
          <label style={{ display: 'inline-flex', alignItems: 'center', gap: '8px', padding: '12px 20px', background: '#0284c7', borderRadius: '8px', cursor: 'pointer' }}>
            <Upload size={18} />
            <span>Upload Medical Scan (JPG/PNG)</span>
            <input type="file" accept="image/*" onChange={handleImageUpload} style={{ display: 'none' }} />
          </label>
          {loading && <p style={{ marginTop: '10px' }}>Processing image steps...</p>}
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(170px, 1fr))', gap: '12px', marginTop: '20px' }}>
            {imageSteps.map((s, idx) => (
              <div key={idx} style={{ background: '#0f172a', padding: '10px', borderRadius: '8px', textAlign: 'center' }}>
                <img src={s.image} alt={s.title} style={{ width: '100%', borderRadius: '6px' }} />
                <h4 style={{ margin: '8px 0 4px', fontSize: '14px' }}>{s.title}</h4>
                <p style={{ fontSize: '12px', color: '#94a3b8' }}>{s.hint}</p>
              </div>
            ))}
          </div>
        </div>
      )}

      {tab === "csv" && (
        <div>
          <label style={{ display: 'inline-flex', alignItems: 'center', gap: '8px', padding: '12px 20px', background: '#10b981', borderRadius: '8px', cursor: 'pointer' }}>
            <FileSpreadsheet size={18} />
            <span>Upload Biomedical CSV File</span>
            <input type="file" accept=".csv" onChange={handleCsvUpload} style={{ display: 'none' }} />
          </label>
          {loading && <p style={{ marginTop: '10px' }}>Training model on CSV...</p>}
          {csvMetrics && (
            <div style={{ marginTop: '20px' }}>
              <p style={{ color: '#4ade80', marginBottom: '12px' }}>Processed {rowsCount} records!</p>
              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '12px' }}>
                <div style={{ background: '#0f172a', padding: '14px', borderRadius: '8px' }}><span>Accuracy</span><h2>{csvMetrics.accuracy}%</h2></div>
                <div style={{ background: '#0f172a', padding: '14px', borderRadius: '8px' }}><span>Precision</span><h2>{csvMetrics.precision}%</h2></div>
                <div style={{ background: '#0f172a', padding: '14px', borderRadius: '8px' }}><span>Recall</span><h2>{csvMetrics.recall}%</h2></div>
                <div style={{ background: '#0f172a', padding: '14px', borderRadius: '8px' }}><span>F1-Score</span><h2>{csvMetrics.f1_score}%</h2></div>
              </div>
            </div>
          )}
        </div>
      )}

      {tab === "live" && (
        <div>
          <button onClick={() => setIsStreaming(!isStreaming)} style={{ display: 'inline-flex', alignItems: 'center', gap: '8px', padding: '12px 20px', background: isStreaming ? '#ef4444' : '#8b5cf6', color: '#fff', border: 'none', borderRadius: '8px', cursor: 'pointer' }}>
            <Radio size={18} />
            <span>{isStreaming ? "Stop Live Stream" : "Start Live Patient Sensor Stream"}</span>
          </button>
          <div style={{ marginTop: '16px', display: 'flex', flexDirection: 'column', gap: '8px' }}>
            {liveData.map((row, idx) => (
              <div key={idx} style={{ background: '#0f172a', padding: '10px 14px', borderRadius: '8px', display: 'flex', justifyContent: 'space-between' }}>
                <span>{row.time}</span>
                <span>HR: <strong>{row.h} BPM</strong> | SpO2: <strong>{row.s}%</strong></span>
                <span style={{ color: row.status.includes("Abnormal") ? '#f87171' : '#4ade80', fontWeight: 'bold' }}>{row.status}</span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
