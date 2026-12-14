import React, { useState, useEffect } from 'react';
import { Cpu } from 'lucide-react';

const API_BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000/api";

export default function TopicLab({ selectedAlgo }) {
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const [hr, setHr] = useState(112);
  const [spo2, setSpo2] = useState(92);
  const [battery, setBattery] = useState(80);
  const [obstacle, setObstacle] = useState("Clear");
  const [dose, setDose] = useState(25);
  const [prior, setPrior] = useState(0.05);
  const [sens, setSens] = useState(0.92);
  const [spec, setSpec] = useState(0.90);
  const [lr, setLr] = useState(0.15);

  useEffect(() => {
    setResult(null);
  }, [selectedAlgo]);

  const runTopicSimulator = async () => {
    setLoading(true);
    try {
      const res = await fetch(`${API_BASE}/simulate/topic`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          algorithm: selectedAlgo?.id,
          params: { hr, spo2, battery, obstacle, start_dose: dose, prior, sensitivity: sens, specificity: spec, lr, epochs: 6 }
        }),
      });
      const data = await res.json();
      setResult(data);
    } catch (err) {
      console.error(err);
    }
    setLoading(false);
  };

  const id = selectedAlgo?.id || "";
  const isUnit2 = ["uncertainty", "bayesian_inference", "naive_bayes", "bayesian_network", "exact_inference_bn", "approx_inference_bn", "causal_networks"].includes(id);
  const isLrTopic = ["gradient_descent", "sgd_training", "backpropagation", "hyperparameter_tuning"].includes(id);

  const gridObstacles = new Set(["2,2", "2,3", "2,4", "4,4", "5,4", "5,2"]);
  const gridVisited = new Set((result?.visited_order || []).map(([r, c]) => `${r},${c}`));
  const gridPath = new Set((result?.optimal_path || []).map(([r, c]) => `${r},${c}`));

  return (
    <div style={{ background: '#0f172a', padding: '20px', borderRadius: '8px' }}>
      <h4 style={{ color: '#38bdf8', marginBottom: '12px' }}>Practical Lab: {selectedAlgo?.name}</h4>

      {id === "intro_ai" && (
        <div style={{ display: 'flex', gap: '12px', marginBottom: '12px' }}>
          <label>Heart Rate: <input type="number" value={hr} onChange={(e) => setHr(e.target.value)} style={{ padding: '6px', width: '70px' }} /></label>
          <label>SpO2 (%): <input type="number" value={spo2} onChange={(e) => setSpo2(e.target.value)} style={{ padding: '6px', width: '70px' }} /></label>
        </div>
      )}

      {id === "agents" && (
        <div style={{ display: 'flex', gap: '12px', marginBottom: '12px' }}>
          <label>Battery (%): <input type="number" value={battery} onChange={(e) => setBattery(e.target.value)} style={{ padding: '6px', width: '70px' }} /></label>
          <select value={obstacle} onChange={(e) => setObstacle(e.target.value)} style={{ padding: '6px' }}>
            <option value="Clear">Clear Path</option>
            <option value="Blocked">Blocked Path</option>
          </select>
        </div>
      )}

      {id === "local_search" && (
        <div style={{ marginBottom: '12px' }}>
          <label>Start Dose (Gy): <input type="number" value={dose} onChange={(e) => setDose(e.target.value)} style={{ padding: '6px', width: '70px' }} /></label>
        </div>
      )}

      {isUnit2 && (
        <div style={{ display: 'flex', gap: '12px', flexWrap: 'wrap', marginBottom: '12px' }}>
          <label>Prior P(H): <input type="number" step="0.01" value={prior} onChange={(e) => setPrior(e.target.value)} style={{ padding: '6px', width: '70px' }} /></label>
          <label>Sensitivity: <input type="number" step="0.01" value={sens} onChange={(e) => setSens(e.target.value)} style={{ padding: '6px', width: '70px' }} /></label>
          <label>Specificity: <input type="number" step="0.01" value={spec} onChange={(e) => setSpec(e.target.value)} style={{ padding: '6px', width: '70px' }} /></label>
        </div>
      )}

      {isLrTopic && (
        <div style={{ marginBottom: '12px' }}>
          <label>Learning Rate: <input type="number" step="0.05" value={lr} onChange={(e) => setLr(e.target.value)} style={{ padding: '6px', width: '75px' }} /></label>
        </div>
      )}

      <button onClick={runTopicSimulator} style={{ display: 'inline-flex', alignItems: 'center', gap: '8px', padding: '10px 18px', background: '#0284c7', color: '#fff', border: 'none', borderRadius: '8px', cursor: 'pointer' }}>
        <Cpu size={16} />
        <span>Run Experiment</span>
      </button>

      {loading && <p style={{ marginTop: '10px' }}>Running simulation...</p>}

      {result?.type === "grid_search" && (
        <div style={{ marginTop: '16px' }}>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(8, 34px)', gap: '4px' }}>
            {Array.from({ length: 64 }).map((_, idx) => {
              const r = Math.floor(idx / 8);
              const c = idx % 8;
              const key = `${r},${c}`;
              let bg = '#1e293b';
              let label = '';
              if (r === 0 && c === 0) { bg = '#10b981'; label = 'S'; }
              else if (r === 7 && c === 7) { bg = '#ef4444'; label = 'G'; }
              else if (gridObstacles.has(key)) { bg = '#475569'; label = 'X'; }
              else if (gridPath.has(key)) { bg = '#f59e0b'; label = '•'; }
              else if (gridVisited.has(key)) { bg = '#0284c7'; }
              return (
                <div key={key} style={{ width: '34px', height: '34px', background: bg, borderRadius: '4px', display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: '12px' }}>
                  {label}
                </div>
              );
            })}
          </div>
          <p style={{ marginTop: '10px', color: '#4ade80' }}>
            Nodes Explored: <strong>{result.nodes_explored}</strong> | Path Length: <strong>{result.path_length}</strong>
          </p>
        </div>
      )}

      {(result?.type === "intro_ai" || result?.type === "agents" || result?.type === "unit2_prob") && (
        <div style={{ marginTop: '16px', padding: '12px', background: '#1e293b', borderRadius: '8px' }}>
          <p style={{ color: '#4ade80', fontWeight: 'bold' }}>{result.decision}</p>
          <ul>
            {result.details?.map((d, i) => (
              <li key={i}>{d}</li>
            ))}
          </ul>
        </div>
      )}

      {result?.type === "local_search" && (
        <div style={{ marginTop: '16px' }}>
          <p style={{ color: '#4ade80' }}>Optimal Dose Converged: <strong>{result.optimal_dose}</strong></p>
          <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', marginTop: '8px' }}>
            {result.history?.map((h, i) => (
              <div key={i} style={{ background: '#1e293b', padding: '8px', borderRadius: '6px', fontSize: '12px' }}>
                Step {h.step}: {h.dose_gy} Gy ({h.tumor_control_score}%)
              </div>
            ))}
          </div>
        </div>
      )}

      {result?.type === "adversarial_search" && (
        <div style={{ marginTop: '16px', padding: '12px', background: '#1e293b', borderRadius: '8px' }}>
          <p>Optimal MAX Value: <strong>{result.optimal_max_value}</strong> | Pruned Branches: <strong>{result.pruned_nodes}</strong></p>
        </div>
      )}

      {result?.type === "csp" && (
        <div style={{ marginTop: '16px', display: 'flex', flexDirection: 'column', gap: '6px' }}>
          {result.assignments?.map((a, i) => (
            <div key={i} style={{ background: '#1e293b', padding: '8px 12px', borderRadius: '6px' }}>
              {a.doctor} → {a.assigned_slot} ({a.constraint})
            </div>
          ))}
        </div>
      )}

      {result?.type === "ml_lab" && (
        <div style={{ marginTop: '16px' }}>
          <p style={{ color: '#38bdf8', marginBottom: '12px' }}>Sample Output: <strong>{result.sample_prediction}</strong></p>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '12px', marginBottom: '12px' }}>
            <div style={{ background: '#1e293b', padding: '12px', borderRadius: '6px' }}><span>Accuracy</span><h3>{result.accuracy}%</h3></div>
            <div style={{ background: '#1e293b', padding: '12px', borderRadius: '6px' }}><span>Precision</span><h3>{result.precision}%</h3></div>
            <div style={{ background: '#1e293b', padding: '12px', borderRadius: '6px' }}><span>Recall</span><h3>{result.recall}%</h3></div>
            <div style={{ background: '#1e293b', padding: '12px', borderRadius: '6px' }}><span>F1-Score</span><h3>{result.f1_score}%</h3></div>
          </div>
          <p style={{ fontSize: '13px', color: '#94a3b8' }}>Training Loss Curve: {result.loss_curve?.join(" → ")}</p>
        </div>
      )}
    </div>
  );
}
