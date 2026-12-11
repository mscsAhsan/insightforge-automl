import type { Row } from './types';
import { mulberry32 } from './stats';

/**
 * Deterministic SYNTHETIC customer-churn sample. Generated in code with a
 * fixed seed - it is not real customer data. The same schema is shipped as
 * public/sample-churn.csv.
 */
export function sampleChurn(n = 900): Row[] {
  const rng = mulberry32(42);
  const gauss = () => {
    let u = 0, v = 0;
    while (!u) u = rng();
    while (!v) v = rng();
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
  };
  const pick = <T,>(arr: T[], weights: number[]): T => {
    let r = rng() * weights.reduce((a, b) => a + b, 0);
    for (let i = 0; i < arr.length; i++) { r -= weights[i]; if (r <= 0) return arr[i]; }
    return arr[arr.length - 1];
  };
  const rows: Row[] = [];
  for (let i = 0; i < n; i++) {
    const tenure = Math.max(1, Math.round(6 + Math.abs(gauss()) * 18 + rng() * 30));
    const contract = pick(['Month-to-month', 'One year', 'Two year'], [0.55, 0.25, 0.2]);
    const plan = pick(['Basic', 'Standard', 'Premium'], [0.4, 0.4, 0.2]);
    const monthly = Math.round((plan === 'Basic' ? 29 : plan === 'Standard' ? 59 : 99) + gauss() * 7 + tenure * 0.15);
    const supportCalls = Math.max(0, Math.round(Math.abs(gauss()) * 2.2));
    const latePayments = Math.max(0, Math.round(Math.abs(gauss()) * 1.4 - 0.4));
    const usageGb = Math.max(1, Math.round(40 + gauss() * 25 + (plan === 'Premium' ? 60 : plan === 'Standard' ? 25 : 0)));
    const age = Math.round(Math.min(85, Math.max(18, 42 + gauss() * 13)));
    const region = pick(['North', 'South', 'East', 'West', 'Central'], [0.24, 0.22, 0.2, 0.19, 0.15]);
    const payment = pick(['Card', 'Bank transfer', 'Cash voucher'], [0.6, 0.3, 0.1]);
    const satisfaction = Math.round(Math.min(10, Math.max(1, 7 - supportCalls * 0.7 - latePayments * 0.5 + gauss() * 1.6)));
    // Latent churn logit: short tenure, month-to-month, high charges, many
    // support calls and low satisfaction raise churn risk.
    let logit = -0.9 - tenure * 0.045 + (monthly - 55) * 0.018 + supportCalls * 0.42 + latePayments * 0.35
      - satisfaction * 0.28 + (contract === 'Month-to-month' ? 0.95 : contract === 'One year' ? -0.35 : -0.9)
      + (payment === 'Cash voucher' ? 0.4 : 0) - usageGb * 0.004;
    const p = 1 / (1 + Math.exp(-logit));
    const churn = rng() < p ? 'Yes' : 'No';
    rows.push({
      customer_id: 10001 + i,
      age,
      tenure_months: tenure,
      contract,
      plan,
      monthly_charge: monthly,
      total_charge: monthly * tenure,
      usage_gb: usageGb,
      support_calls: supportCalls,
      late_payments: latePayments,
      satisfaction_score: rng() < 0.04 ? null : satisfaction, // a few missing, on purpose
      region,
      payment_method: payment,
      churn,
    });
  }
  return rows;
}
