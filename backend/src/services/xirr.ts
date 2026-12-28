export interface CashFlow {
  amount: number; // negative: money in, positive: money out or current value
  date: Date;
}

// Annual rate (percent) at which the flows net to zero, or null when it cannot be said:
// under 30 days of history annualises a small move into a huge number.
export function xirrPercent(flows: CashFlow[]): number | null {
  if (flows.length < 2) return null;
  const start = Math.min(...flows.map((f) => f.date.getTime()));
  const years = flows.map((f) => (f.date.getTime() - start) / (365 * 86_400_000));
  if (Math.max(...years) < 30 / 365) return null;
  const npv = (rate: number) => flows.reduce((sum, f, i) => sum + f.amount / Math.pow(1 + rate, years[i]), 0);
  let low = -0.9999;
  let high = 100;
  if (npv(low) * npv(high) > 0) return null;
  for (let i = 0; i < 200; i++) {
    const mid = (low + high) / 2;
    if (npv(low) * npv(mid) <= 0) high = mid;
    else low = mid;
  }
  return ((low + high) / 2) * 100;
}
