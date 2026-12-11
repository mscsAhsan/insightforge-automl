import { trainAll, TrainConfig } from '../lib/engine';
import type { Table } from '../lib/core';

let cancelled = false;

self.onmessage = (e: MessageEvent) => {
  const msg = e.data as { type: string; table?: Table; config?: TrainConfig };
  if (msg.type === 'cancel') { cancelled = true; return; }
  if (msg.type === 'train' && msg.table && msg.config) {
    cancelled = false;
    try {
      const output = trainAll(msg.table, msg.config, (text, frac) => {
        (self as unknown as Worker).postMessage({ type: 'progress', text, frac });
      }, () => cancelled);
      (self as unknown as Worker).postMessage({ type: 'done', output });
    } catch (err) {
      (self as unknown as Worker).postMessage({ type: 'error', message: (err as Error).message });
    }
  }
};
