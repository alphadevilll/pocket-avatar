import { ScopedStorage, type FolderRef } from '@daniele-rolli/capacitor-scoped-storage';
import { MODELS, type Kind } from './stock';

const FOLDER_KEY = 'pocket-avatar-data-folder';
const PIECE = 16 * 1024 * 1024;

export function getDataFolder(): FolderRef | undefined {
  try {
    const value = localStorage.getItem(FOLDER_KEY);
    return value ? (JSON.parse(value) as FolderRef) : undefined;
  } catch {
    return undefined;
  }
}

export async function pickDataFolder(): Promise<FolderRef> {
  const { folder } = await ScopedStorage.pickFolder();
  localStorage.setItem(FOLDER_KEY, JSON.stringify(folder));
  return folder;
}

function chunks(k: Kind) {
  const model = MODELS[k];
  return Object.entries(model.files).flatMap(([file, [size, sums]]) =>
    sums.map((sum, index) => ({
      file,
      index,
      sum,
      size: Math.min(PIECE, size - index * PIECE),
      path: `models/${k}/${model.rev}/${file}/${index}.bin`,
      key: `https://brain.local/${file}?${index}`,
    })),
  );
}

function decodeBase64(value: string) {
  const binary = atob(value);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

function encodeBase64(bytes: Uint8Array) {
  let binary = '';
  for (let i = 0; i < bytes.length; i += 0x8000)
    binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(binary);
}

/** Copy a completed browser-cached model into the user-selected Android folder. */
export async function saveModelToFolder(folder: FolderRef, k: Kind, progress: (part: number) => void = () => {}) {
  const model = MODELS[k];
  const cache = await caches.open(`brain-${k}-${model.rev.slice(0, 8)}`);
  const list = chunks(k);
  let saved = 0;
  for (const item of list) {
    const response = await cache.match(item.key);
    if (!response) throw new Error(`Missing cached model part: ${item.file} #${item.index}`);
    const bytes = new Uint8Array(await response.arrayBuffer());
    const parent = item.path.slice(0, item.path.lastIndexOf('/'));
    await ScopedStorage.mkdir({ folder, path: parent, recursive: true });
    await ScopedStorage.writeFile({
      folder,
      path: item.path,
      data: encodeBase64(bytes),
      encoding: 'base64',
      mimeType: 'application/octet-stream',
    });
    saved += item.size;
    progress(saved / model.size);
  }
}

/** Restore a complete model from the selected folder into Cache Storage for the model worker. */
export async function restoreModelFromFolder(folder: FolderRef, k: Kind): Promise<boolean> {
  const model = MODELS[k];
  const list = chunks(k);
  const checks = await Promise.all(
    list.map(item => ScopedStorage.exists({ folder, path: item.path }).catch(() => ({ exists: false, isDirectory: false }))),
  );
  if (checks.some(result => !result.exists)) return false;
  const cache = await caches.open(`brain-${k}-${model.rev.slice(0, 8)}`);
  for (const item of list) {
    const result = await ScopedStorage.readFile({ folder, path: item.path, encoding: 'base64' });
    const bytes = decodeBase64(result.data);
    if (bytes.byteLength !== item.size) throw new Error(`Invalid saved model part: ${item.file} #${item.index}`);
    await cache.put(item.key, new Response(bytes));
  }
  return true;
}
