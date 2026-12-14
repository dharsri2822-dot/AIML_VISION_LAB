import './App.css';
import React, { useState, useEffect } from 'react';
import { BookOpen, Play, Cpu } from 'lucide-react';
import Simulator from './Simulator';

const API_BASE = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000/api";


export default function App() {
  const [syllabus, setSyllabus] = useState({});
  const [selectedUnit, setSelectedUnit] = useState("unit1");
  const [selectedAlgo, setSelectedAlgo] = useState(null);
  const [mode, setMode] = useState("theory");

  useEffect(() => {
    fetch(`${API_BASE}/syllabus`)
      .then((res) => res.json())
      .then((data) => {
        setSyllabus(data);
        if (data.unit1?.algorithms?.length) {
          setSelectedAlgo(data.unit1.algorithms[0]);
        }
      })
      .catch((err) => console.error("Backend connection error:", err));
  }, []);

  const handleUnitChange = (unitKey) => {
    setSelectedUnit(unitKey);
    setSelectedAlgo(syllabus[unitKey]?.algorithms[0] || null);
  };

  const currentUnit = syllabus[selectedUnit];

  return (
    <div style={{ display: 'flex', minHeight: '100vh', background: '#0f172a', color: '#f8fafc', fontFamily: 'sans-serif' }}>
      <aside style={{ width: '260px', background: '#1e293b', padding: '20px', borderRight: '1px solid #334155' }}>
        <h2 style={{ color: '#38bdf8', display: 'flex', alignItems: 'center', gap: '8px' }}>
          <Cpu />
          <span>ML Vision Lab</span>
        </h2>
        <p style={{ fontSize: '12px', color: '#94a3b8', marginBottom: '24px' }}>23BM1611 Biomedical AI & ML</p>

        {Object.keys(syllabus).map((key, idx) => (
          <button
            key={key}
            onClick={() => handleUnitChange(key)}
            style={{
              display: 'block',
              width: '100%',
              textAlign: 'left',
              padding: '12px',
              marginBottom: '8px',
              borderRadius: '8px',
              border: 'none',
              cursor: 'pointer',
              background: selectedUnit === key ? '#0284c7' : 'transparent',
              color: selectedUnit === key ? '#fff' : '#cbd5e1',
              fontWeight: selectedUnit === key ? 'bold' : 'normal',
            }}
          >
            Unit {idx + 1}
          </button>
        ))}
      </aside>

      <main style={{ flex: 1, padding: '32px' }}>
        {!currentUnit ? (
          <p style={{ color: '#38bdf8' }}>Connecting to FastAPI Backend (http://127.0.0.1:8000)...</p>
        ) : (
          <div>
            <h1>{currentUnit.title}</h1>
            <p style={{ color: '#94a3b8', marginBottom: '24px' }}>{currentUnit.description}</p>

            <div style={{ display: 'flex', gap: '10px', flexWrap: 'wrap', marginBottom: '24px' }}>
              {currentUnit.algorithms.map((algo) => (
                <button
                  key={algo.id}
                  onClick={() => setSelectedAlgo(algo)}
                  style={{
                    padding: '10px 16px',
                    borderRadius: '20px',
                    border: '1px solid #38bdf8',
                    background: selectedAlgo?.id === algo.id ? '#38bdf8' : 'transparent',
                    color: selectedAlgo?.id === algo.id ? '#0f172a' : '#38bdf8',
                    fontWeight: 'bold',
                    cursor: 'pointer',
                  }}
                >
                  {algo.name}
                </button>
              ))}
            </div>

            {selectedAlgo && (
              <div style={{ background: '#1e293b', padding: '24px', borderRadius: '12px' }}>
                <div style={{ display: 'flex', gap: '12px', marginBottom: '20px' }}>
                  <button
                    onClick={() => setMode("theory")}
                    style={{ padding: '10px 20px', borderRadius: '8px', border: 'none', cursor: 'pointer', background: mode === 'theory' ? '#10b981' : '#334155', color: '#fff', display: 'flex', alignItems: 'center', gap: '6px' }}
                  >
                    <BookOpen size={18} />
                    <span>Theory & Flowchart</span>
                  </button>
                  <button
                    onClick={() => setMode("practical")}
                    style={{ padding: '10px 20px', borderRadius: '8px', border: 'none', cursor: 'pointer', background: mode === 'practical' ? '#8b5cf6' : '#334155', color: '#fff', display: 'flex', alignItems: 'center', gap: '6px' }}
                  >
                    <Play size={18} />
                    <span>Practical Simulator</span>
                  </button>
                </div>

                {mode === "theory" ? (
                  <div>
                    <h3>Concept Overview</h3>
                    <p style={{ lineHeight: '1.6', color: '#e2e8f0' }}>{selectedAlgo.theory}</p>

                    <h4 style={{ marginTop: '20px' }}>Step-by-Step Pipeline</h4>
                    <div style={{ display: 'flex', gap: '12px', flexWrap: 'wrap', margin: '12px 0' }}>
                      {selectedAlgo.steps.map((step, i) => (
                        <div key={i} style={{ background: '#0f172a', padding: '12px 16px', borderRadius: '8px', borderLeft: '4px solid #38bdf8' }}>
                          <strong>Step {i + 1}:</strong> {step}
                        </div>
                      ))}
                    </div>

                    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '20px', marginTop: '20px' }}>
                      <div style={{ background: '#0f172a', padding: '16px', borderRadius: '8px' }}>
                        <h4 style={{ color: '#4ade80' }}>Advantages</h4>
                        <ul>
                          {selectedAlgo.pros.map((p, i) => (
                            <li key={i}>{p}</li>
                          ))}
                        </ul>
                      </div>
                      <div style={{ background: '#0f172a', padding: '16px', borderRadius: '8px' }}>
                        <h4 style={{ color: '#f87171' }}>Limitations</h4>
                        <ul>
                          {selectedAlgo.cons.map((c, i) => (
                            <li key={i}>{c}</li>
                          ))}
                        </ul>
                      </div>
                    </div>
                  </div>
                ) : (
                  <Simulator selectedAlgo={selectedAlgo} />
                )}
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  );
}
