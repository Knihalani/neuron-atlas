import { useEffect, useState } from 'react';
import { Dock } from './components/Dock';
import { Header } from './components/Header';
import { Panel } from './components/Panel';
import { Space } from './components/Space';
import { fromDrop } from './files';
import { followHistory, useAtlas } from './store';

export default function App() {
  const atlas = useAtlas((s) => s.atlas);
  const error = useAtlas((s) => s.error);
  const dismiss = useAtlas((s) => s.dismissError);
  const [dropping, setDropping] = useState(false);

  useEffect(() => {
    if (!useAtlas.getState().atlas) void useAtlas.getState().openExample();
    return followHistory();
  }, []);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement;
      const typing = target instanceof HTMLInputElement;
      if (event.key === '/' && !typing && !event.metaKey && !event.ctrlKey) {
        event.preventDefault();
        document.getElementById('find')?.focus();
      }
      if (event.key !== 'Escape' || document.querySelector(':popover-open')) return;
      if (typing) return target.blur();
      useAtlas.getState().back();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  return (
    <div
      className="app"
      onDragOver={(event) => {
        if (!event.dataTransfer.types.includes('Files')) return;
        event.preventDefault();
        setDropping(true);
      }}
      onDragLeave={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDropping(false);
      }}
      onDrop={(event) => {
        event.preventDefault();
        setDropping(false);
        void fromDrop(event.dataTransfer).then((files) => {
          if (files.length) useAtlas.getState().openModel({ kind: 'files', files });
        });
      }}
    >
      {atlas && <Space atlas={atlas} key={atlas.model.name + atlas.backend} />}
      <Header atlas={atlas} />
      {atlas ? (
        <main>
          <Panel atlas={atlas} />
          <Dock atlas={atlas} />
        </main>
      ) : !error && <p className="opening">Opening the atlas…</p>}
      {error && (
        <div className="error" role="alert">
          <p>{error}</p>
          <button className="quiet" onClick={dismiss}>Dismiss</button>
        </div>
      )}
      {dropping && <div className="drop">Drop the model folder to map it</div>}
    </div>
  );
}
