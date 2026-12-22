import type { UploadedFile } from './types';

export function fromInput(list: FileList | File[]): UploadedFile[] {
  return [...list].map((file) => ({ file, path: file.webkitRelativePath || file.name }));
}

async function walk(entry: FileSystemEntry): Promise<UploadedFile[]> {
  if (entry.isFile) {
    const file = await new Promise<File>((resolve, reject) => (entry as FileSystemFileEntry).file(resolve, reject));
    return [{ file, path: entry.fullPath.replace(/^\/+/, '') || file.name }];
  }
  if (!entry.isDirectory) return [];
  const reader = (entry as FileSystemDirectoryEntry).createReader();
  const files: UploadedFile[] = [];
  for (;;) {
    // Browsers hand directories back in batches; an empty one means the end.
    const batch = await new Promise<FileSystemEntry[]>((resolve, reject) => reader.readEntries(resolve, reject));
    if (!batch.length) return files;
    for (const child of batch) files.push(...await walk(child));
  }
}

export async function fromDrop(data: DataTransfer): Promise<UploadedFile[]> {
  const entries = Array.from(data.items).map((item) => item.webkitGetAsEntry()).filter((entry): entry is FileSystemEntry => !!entry);
  if (!entries.length) return fromInput(data.files);
  return (await Promise.all(entries.map(walk))).flat();
}
