import { useMemo } from 'react';
import { featureById } from '../probes';
import { selectedNeuronRecord, useAtlasStore } from '../store';
import type { AnalysisResult } from '../types';

function signed(value: number): string {
  return `${value >= 0 ? '+' : ''}${value.toFixed(2)}`;
}

export function Inspector({ result }: { result: AnalysisResult }) {
  const selectedIndex = useAtlasStore((s) => s.selectedNeuron);
  const hoveredIndex = useAtlasStore((s) => s.hoveredNeuron);
  const selectNeuron = useAtlasStore((s) => s.selectNeuron);
  const index = selectedIndex ?? hoveredIndex;
  const neuron = useMemo(() => selectedNeuronRecord(result, index), [result, index]);
  const pinned = selectedIndex !== null;

  if (!neuron) {
    return (
      <aside className="inspector empty glass-panel">
        <div className="section-label">Neuron inspector</div>
        <p>Select a point to inspect its selectivity, direct output leverage, and strongest probes.</p>
        <div className="legend-row"><span className="legend-dot large" />larger points carry more direct influence</div>
        <div className="legend-row"><span className="legend-dot bright" />brighter points respond more selectively</div>
      </aside>
    );
  }

  const cluster = result.clusters.find((item) => item.id === neuron.cluster);
  const maxFeature = Math.max(0.001, ...neuron.topFeatures.map((item) => Math.abs(item.score)));

  return (
    <aside className="inspector glass-panel">
      <div className="inspector-head">
        <div>
          <div className="eyebrow">{pinned ? 'SELECTED NEURON' : 'HOVERED NEURON'}</div>
          <h2>L{neuron.layer} · U{neuron.unit}</h2>
          <div className="neuron-label">{neuron.label}</div>
        </div>
        {pinned && <button className="close-button" onClick={() => selectNeuron(null)}>×</button>}
      </div>

      <div className="metric-grid">
        <div><span>confidence</span><strong>{Math.round(neuron.confidence * 100)}%</strong></div>
        <div><span>selectivity</span><strong>{neuron.specificity.toFixed(2)}</strong></div>
        <div><span>influence</span><strong>{Math.round(neuron.causalScore * 100)}%</strong></div>
        <div><span>cluster</span><strong style={{ color: `hsl(${cluster?.hue ?? 190} 85% 70%)` }}>{cluster?.label ?? 'unclustered'}</strong></div>
      </div>

      <div className="panel-section">
        <div className="section-label">Effect profile</div>
        <div className="feature-bars">
          {neuron.topFeatures.map((item) => {
            const feature = featureById(item.feature);
            const width = Math.min(100, Math.abs(item.score) / maxFeature * 100);
            return (
              <div className="feature-bar" key={item.feature}>
                <div className="feature-bar-label"><span>{feature.label}</span><b>{signed(item.score)}</b></div>
                <div className="bar-track">
                  <div className={item.score >= 0 ? 'bar-fill positive' : 'bar-fill negative'} style={{ width: `${width}%`, background: `hsl(${feature.hue} 82% 58%)` }} />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      <div className="panel-section">
        <div className="section-label">Strongest probes</div>
        <div className="probe-list">
          {neuron.topProbes.slice(0, 4).map((probe, index) => (
            <div className="probe-item" key={index}>
              <div className="probe-score">{signed(probe.activation)}σ</div>
              <div className="probe-text">{probe.probe}</div>
            </div>
          ))}
        </div>
      </div>

      <div className="inspector-note">
        Labels are functional hypotheses from controlled contrast probes; influence combines activation strength with downstream projection norm.
      </div>
    </aside>
  );
}
