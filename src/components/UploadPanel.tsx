import { useRef, useState } from 'react';
import { useAtlasStore } from '../store';
import type { UploadedFile } from '../types';

function uploadedFiles(list: FileList | File[]): UploadedFile[] {
  return [...list].map((file) => ({
    file,
    path: (file as File & { webkitRelativePath?: string }).webkitRelativePath || file.name,
  }));
}

function traverseEntry(entry: FileSystemEntry): Promise<UploadedFile[]> {
  if (entry.isFile) {
    return new Promise((resolve, reject) => {
      (entry as FileSystemFileEntry).file((file) => {
        resolve([{ file, path: entry.fullPath.replace(/^\/+/, '') || file.name }]);
      }, reject);
    });
  }
  if (!entry.isDirectory) return Promise.resolve([]);
  const reader = (entry as FileSystemDirectoryEntry).createReader();
  const readBatch = () => new Promise<FileSystemEntry[]>((resolve, reject) => reader.readEntries(resolve, reject));
  return (async () => {
    const entries: FileSystemEntry[] = [];
    for (;;) {
      const batch = await readBatch();
      if (!batch.length) break;
      entries.push(...batch);
    }
    const files: UploadedFile[] = [];
    for (const child of entries) files.push(...await traverseEntry(child));
    return files;
  })();
}

async function droppedFiles(dataTransfer: DataTransfer): Promise<UploadedFile[]> {
  const entries = Array.from(dataTransfer.items)
    .map((item) => item.webkitGetAsEntry())
    .filter((entry): entry is FileSystemEntry => !!entry);
  if (!entries.length) return uploadedFiles(dataTransfer.files);
  const files: UploadedFile[] = [];
  for (const entry of entries) files.push(...await traverseEntry(entry));
  return files;
}

export function UploadPanel() {
  const analyzeFiles = useAtlasStore((s) => s.analyzeFiles);
  const analyzeRepo = useAtlasStore((s) => s.analyzeRepo);
  const status = useAtlasStore((s) => s.status);
  const progress = useAtlasStore((s) => s.progress);
  const error = useAtlasStore((s) => s.error);
  const [repo, setRepo] = useState('distilgpt2');
  const [dragging, setDragging] = useState(false);
  const [fileCount, setFileCount] = useState<number | null>(null);
  const directoryInput = useRef<HTMLInputElement | null>(null);
  const fileInput = useRef<HTMLInputElement | null>(null);
  const running = status === 'running';

  const startFiles = (files: UploadedFile[]) => {
    setFileCount(files.length);
    analyzeFiles(files);
  };

  return (
    <section className="upload-shell">
      <div className="upload-copy">
        <div className="eyebrow">LOCAL MODEL INTERPRETABILITY</div>
        <h1>Every neuron, measured in the open.</h1>
        <p>
          Upload a GPT-2 or GPT-NeoX safetensors model. Neuron Atlas runs it in your browser,
          probes MLP units against controlled contrasts, then maps the resulting functional structure in 3D.
        </p>
      </div>

      <div
        className={`drop-zone ${dragging ? 'dragging' : ''}`}
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          if (!running && (event.dataTransfer.files.length || event.dataTransfer.items.length)) {
            void droppedFiles(event.dataTransfer).then((files) => {
              if (files.length) startFiles(files);
            });
          }
        }}
      >
        <div className="drop-orbit" />
        <div className="drop-title">Drop model folder here</div>
        <div className="drop-subtitle">config.json · tokenizer files · model.safetensors</div>
        <div className="drop-actions">
          <button disabled={running} onClick={() => directoryInput.current?.click()}>Choose folder</button>
          <button className="secondary" disabled={running} onClick={() => fileInput.current?.click()}>Choose files</button>
        </div>
        <input
          ref={directoryInput}
          type="file"
          multiple
          style={{ display: 'none' }}
          {...({ webkitdirectory: '', directory: '' } as Record<string, string>)}
          onChange={(event) => event.target.files?.length && startFiles(uploadedFiles(event.target.files))}
        />
        <input
          ref={fileInput}
          type="file"
          multiple
          style={{ display: 'none' }}
          onChange={(event) => event.target.files?.length && startFiles(uploadedFiles(event.target.files))}
        />
        {fileCount !== null && <div className="file-count">{fileCount} files selected</div>}
      </div>

      <div className="repo-panel">
        <label htmlFor="repo-input">Or load from Hugging Face</label>
        <div className="repo-row">
          <input id="repo-input" value={repo} onChange={(event) => setRepo(event.target.value)} spellCheck={false} />
          <button disabled={running} onClick={() => analyzeRepo(repo)}>Load</button>
        </div>
        <div className="preset-row">
          <button className="preset" disabled={running} onClick={() => { setRepo('distilgpt2'); analyzeRepo('distilgpt2'); }}>
            distilgpt2 · 82M
          </button>
          <button className="preset" disabled={running} onClick={() => { setRepo('EleutherAI/pythia-70m'); analyzeRepo('EleutherAI/pythia-70m'); }}>
            pythia-70m · 70M
          </button>
        </div>
        <p className="fine-print">Weights stream into browser memory only. Inference and neuron analysis stay on this machine.</p>
      </div>

      {running && (
        <div className="loading-panel">
          <div className="loading-top">
            <span>{progress.stage}</span>
            <span>{Math.round(progress.value * 100)}%</span>
          </div>
          <div className="progress-track"><div style={{ width: `${progress.value * 100}%` }} /></div>
          <div className="loading-detail">{progress.detail}</div>
        </div>
      )}

      {error && (
        <div className="error-panel">
          <strong>Analysis stopped</strong>
          <span>{error}</span>
        </div>
      )}
    </section>
  );
}
