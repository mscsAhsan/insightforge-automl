import { runTraining } from '../lib/ml';
import type { Row, TrainSettings } from '../lib/types';

export interface TrainRequest { type: 'train'; rows: Row[]; settings: TrainSettings }

self.onmessage = (e: MessageEvent<TrainRequest>) => {
  const msg = e.data;
  if (msg.type !== 'train') return;
  try {
    const output = runTraining(msg.rows, msg.settings, (pct, label) => {
      (self as unknown as Worker).postMessage({ type: 'progress', pct, label });
    });
    (self as unknown as Worker).postMessage({ type: 'result', output });
  } catch (err) {
    (self as unknown as Worker).postMessage({
      type: 'error',
      message: err instanceof Error ? err.message : 'Training failed for an unknown reason.',
    });
  }
};
