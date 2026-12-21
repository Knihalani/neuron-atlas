import { useAtlasStore } from '../store';
import type { AnalysisResult } from '../types';

export function ControlPanel({ result }: { result: AnalysisResult }) {
  const layoutMode = useAtlasStore((s) => s.layoutMode);
  const setLayoutMode = useAtlasStore((s) => s.setLayoutMode);
  const featureFilter = useAtlasStore((s) => s.featureFilter);
  const setFeatureFilter = useAtlasStore((s) => s.setFeatureFilter);
  const clusterFilter = useAtlasStore((s) => s.clusterFilter);
  const setClusterFilter = useAtlasStore((s) => s.setClusterFilter);
  const minImportance = useAtlasStore((s) => s.minImportance);
  const setMinImportance = useAtlasStore((s) => s.setMinImportance);
  const pointScale = useAtlasStore((s) => s.pointScale);
  const setPointScale = useAtlasStore((s) => s.setPointScale);
  const reset = useAtlasStore((s) => s.reset);

  return (
    <aside className="control-panel glass-panel">
      <div className="panel-section compact-model">
        <div className="model-id">{result.model.name}</div>
        <div className="model-stats">
          <span>{(result.model.parameterCount / 1e6).toFixed(1)}M params</span>
          <span>{result.model.layerCount} layers</span>
          <span>{result.model.intermediateSize.toLocaleString()} units / layer</span>
        </div>
      </div>

      <div className="panel-section">
        <div className="section-label">Projection</div>
        <div className="segmented">
          <button className={layoutMode === 'semantic' ? 'active' : ''} onClick={() => setLayoutMode('semantic')}>Effect map</button>
          <button className={layoutMode === 'architecture' ? 'active' : ''} onClick={() => setLayoutMode('architecture')}>Architecture</button>
        </div>
      </div>

      <div className="panel-section">
        <div className="section-label">Characteristic lens</div>
        <div className="feature-list">
          <button className={featureFilter === null ? 'feature-chip active' : 'feature-chip'} onClick={() => setFeatureFilter(null)}>
            All effects
          </button>
          {result.features.map((feature) => (
            <button
              key={feature.id}
              className={featureFilter === feature.id ? 'feature-chip active' : 'feature-chip'}
              style={{ '--hue': feature.hue } as React.CSSProperties}
              onClick={() => setFeatureFilter(feature.id)}
            >
              {feature.label}
            </button>
          ))}
        </div>
      </div>

      <div className="panel-section">
        <div className="section-label">Clusters</div>
        <div className="cluster-list">
          <button className={clusterFilter === null ? 'cluster-chip active' : 'cluster-chip'} onClick={() => setClusterFilter(null)}>All</button>
          {result.clusters.slice().sort((a, b) => b.size - a.size).slice(0, 10).map((cluster) => (
            <button
              key={cluster.id}
              className={clusterFilter === cluster.id ? 'cluster-chip active' : 'cluster-chip'}
              style={{ '--hue': cluster.hue } as React.CSSProperties}
              onClick={() => setClusterFilter(cluster.id)}
              title={cluster.label}
            >
              <i />{cluster.label}<span>{cluster.size}</span>
            </button>
          ))}
        </div>
      </div>

      <div className="panel-section sliders">
        <label>
          <span>Importance floor</span>
          <output>{Math.round(minImportance * 100)}%</output>
          <input type="range" min="0" max="0.9" step="0.01" value={minImportance} onChange={(event) => setMinImportance(Number(event.target.value))} />
        </label>
        <label>
          <span>Point scale</span>
          <output>{pointScale.toFixed(1)}×</output>
          <input type="range" min="0.5" max="2.5" step="0.1" value={pointScale} onChange={(event) => setPointScale(Number(event.target.value))} />
        </label>
      </div>

      <button className="reset-button" onClick={reset}>Analyze another model</button>
    </aside>
  );
}
