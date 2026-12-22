/**
 * Reads the tensor index out of a PyTorch checkpoint. A pickle is a small
 * program; this runs only the data-building instructions and never calls
 * anything it names, so opening an untrusted file cannot execute code.
 */
export interface Storage { dtype: string; key: string; elements: number }
export interface PickledTensor { storage: Storage; offset: number; shape: number[]; stride: number[] }

const DTYPES: Record<string, string> = {
  FloatStorage: 'F32', HalfStorage: 'F16', BFloat16Storage: 'BF16', DoubleStorage: 'F64',
  LongStorage: 'I64', IntStorage: 'I32', BoolStorage: 'BOOL', ByteStorage: 'U8', CharStorage: 'I8', ShortStorage: 'I16',
};

const MARK = Symbol('mark');
class Global { constructor(readonly name: string) {} }

export function isPickledTensor(value: unknown): value is PickledTensor {
  return !!value && typeof value === 'object' && 'storage' in value && 'stride' in value;
}

function call(target: unknown, args: unknown[]): unknown {
  const name = target instanceof Global ? target.name : '';
  if (name === 'torch._utils._rebuild_tensor_v2' || name === 'torch._utils._rebuild_tensor') {
    return { storage: args[0], offset: args[1], shape: args[2], stride: args[3] } as PickledTensor;
  }
  if (name === 'torch._utils._rebuild_parameter' || name === 'torch._utils._rebuild_parameter_with_state') return args[0];
  if (name === 'collections.OrderedDict') return new Map();
  return { opaque: name };
}

/** Runs one pickle starting at `at`; returns its value and where the next one begins. */
export function unpickle(bytes: Uint8Array, at = 0): { value: unknown; end: number } {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const text = new TextDecoder();
  const stack: unknown[] = [];
  const memo = new Map<number, unknown>();
  let p = at;
  const take = (n: number) => {
    if (p + n > bytes.length) throw new RangeError('The checkpoint index is cut short');
    p += n;
    return p - n;
  };
  const string = (n: number) => { const s = take(n); return text.decode(bytes.subarray(s, s + n)); };
  const line = () => { const s = p; while (bytes[take(1)] !== 10); return text.decode(bytes.subarray(s, p - 1)); };
  const toMark = () => stack.splice(stack.lastIndexOf(MARK)).slice(1);
  const top = () => stack[stack.length - 1];
  const setItems = (target: unknown, items: unknown[]) => {
    if (target instanceof Map) for (let i = 0; i < items.length; i += 2) target.set(items[i], items[i + 1]);
  };

  for (;;) {
    const op = bytes[take(1)];
    switch (op) {
      case 0x80: take(1); break;                                                   // PROTO
      case 0x95: take(8); break;                                                   // FRAME
      case 0x2e: return { value: stack.pop(), end: p };                            // STOP
      case 0x28: stack.push(MARK); break;
      case 0x30: stack.pop(); break;
      case 0x4e: stack.push(null); break;
      case 0x88: stack.push(true); break;
      case 0x89: stack.push(false); break;
      case 0x4b: stack.push(bytes[take(1)]); break;
      case 0x4d: stack.push(view.getUint16(take(2), true)); break;
      case 0x4a: stack.push(view.getInt32(take(4), true)); break;
      case 0x47: stack.push(view.getFloat64(take(8))); break;
      case 0x8a: {                                                                 // LONG1
        const n = bytes[take(1)];
        const s = take(n);
        let value = 0n;
        for (let i = n - 1; i >= 0; i--) value = (value << 8n) | BigInt(bytes[s + i]);
        if (n && bytes[s + n - 1] & 0x80) value -= 1n << BigInt(8 * n);
        stack.push(Number(value));
        break;
      }
      case 0x58: case 0x54: stack.push(string(view.getUint32(take(4), true))); break;
      case 0x8c: case 0x55: stack.push(string(bytes[take(1)])); break;
      case 0x42: { const n = view.getUint32(take(4), true); take(n); stack.push(null); break; }
      case 0x43: { const n = bytes[take(1)]; take(n); stack.push(null); break; }
      case 0x63: { const module = line(); stack.push(new Global(`${module}.${line()}`)); break; }
      case 0x93: { const name = stack.pop(); stack.push(new Global(`${stack.pop()}.${name}`)); break; }
      case 0x29: stack.push([]); break;
      case 0x5d: stack.push([]); break;
      case 0x7d: stack.push(new Map()); break;
      case 0x85: stack.push(stack.splice(-1)); break;
      case 0x86: stack.push(stack.splice(-2)); break;
      case 0x87: stack.push(stack.splice(-3)); break;
      case 0x74: case 0x6c: stack.push(toMark()); break;
      case 0x64: { const map = new Map(); setItems(map, toMark()); stack.push(map); break; }
      case 0x61: { const item = stack.pop(); (top() as unknown[]).push(item); break; }
      case 0x65: { const items = toMark(); for (const item of items) (top() as unknown[]).push(item); break; }
      case 0x73: { const items = stack.splice(-2); setItems(top(), items); break; }
      case 0x75: { const items = toMark(); setItems(top(), items); break; }
      case 0x52: case 0x81: { const args = stack.pop() as unknown[]; stack.push(call(stack.pop(), args)); break; }
      case 0x62: stack.pop(); break;                                               // BUILD: attributes are irrelevant here
      case 0x51: {                                                                 // BINPERSID: a storage
        const [, type, key, , elements] = stack.pop() as [string, Global, string, string, number];
        const kind = type.name.split('.').pop()!;
        stack.push({ dtype: DTYPES[kind] ?? kind, key: String(key), elements } as Storage);
        break;
      }
      case 0x71: memo.set(bytes[take(1)], top()); break;
      case 0x72: memo.set(view.getUint32(take(4), true), top()); break;
      case 0x94: memo.set(memo.size, top()); break;
      case 0x68: stack.push(memo.get(bytes[take(1)])); break;
      case 0x6a: stack.push(memo.get(view.getUint32(take(4), true))); break;
      default: throw new Error(`This PyTorch checkpoint uses an unsupported format (code 0x${op.toString(16)})`);
    }
  }
}
