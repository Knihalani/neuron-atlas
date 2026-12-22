import { ControlPanel } from './components/ControlPanel';
import { Inspector } from './components/Inspector';
import { NeuronScene } from './components/NeuronScene';
import { UploadPanel } from './components/UploadPanel';
import { useAtlasStore } from './store';

export default function App() {
  const status = useAtlasStore((s) => s.status);
  const result = useAtlasStore((s) => s.result);
  const complete = status === 'complete' && result;

  return (
    <main className="app-shell">
      <header className="topbar">
        <div className="wordmark">
          <span className="wordmark-mark" />
          <span>NEURON</span>
          <b>ATLAS</b>
        </div>
        <div className="topbar-meta">
          <span>client-side inference</span>
          <span>safetensors</span>
          <span>webgpu</span>
        </div>
      </header>
      {complete ? (
        <div className="atlas-layout">
          <ControlPanel result={result} />
          <NeuronScene result={result} />
          <Inspector result={result} />
        </div>
      ) : (
        <UploadPanel />
      )}
    </main>
  );
}
