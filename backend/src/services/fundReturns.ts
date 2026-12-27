// src/services/fundReturns.ts
// Turns mfapi.in NAV history into a clean series and computes trailing
// (point-to-point) returns the way factsheets and research sites do: as of the
// fund's latest NAV, against the NAV on the same date 1M/3M/6M/1Y/3Y/5Y/10Y
// earlier. Absolute % up to one year, annualised (CAGR) % beyond that.

export type NavPoint = {
  date: string; // as given by mfapi.in, dd-mm-yyyy
  time: number; // that date at 00:00 UTC, in ms
  nav: number; // adjusted for later unit splits; the newest NAV is never adjusted
};

export type NavSeries = {
  points: NavPoint[]; // valid NAVs, oldest first
  closed: boolean; // the newest entry has NAV 0: the fund has matured or closed
};

export type TrailingReturns = {
  return1m: number | null;
  return3m: number | null;
  return6m: number | null;
  return1y: number | null;
  return3y: number | null;
  return5y: number | null;
  return10y: number | null;
};

const DAY_MS = 24 * 60 * 60 * 1000;

// A fund whose latest NAV is older than this has stopped publishing NAVs
// (matured, merged or wound up), so it has no current trailing returns.
const MAX_LATEST_NAV_AGE_DAYS = 14;

// The start NAV is the NAV on the start date or, when that day was a holiday,
// the last NAV before it. A longer gap means the history has a hole.
const MAX_START_GAP_DAYS = 7;

// Unit splits and face-value changes (an ETF going 1:10, a liquid fund moving
// from ₹1,000 to ₹100 face value) appear as a one-day NAV change of about
// 10x, 100x or 1000x. Within 25% of those factors it cannot be a real move.
const SPLIT_FACTORS = [10, 100, 1000];
const SPLIT_TOLERANCE = 0.25;

function parseMfapiDate(date: string): number {
  const [d, m, y] = String(date).split("-").map(Number);
  return Date.UTC(y, m - 1, d);
}

// Multiplier for the NAVs before a one-day change of `ratio` (newer ÷ older):
// 1/k for a 1:k split, k for a k:1 consolidation, 1 for a normal day.
function splitAdjustment(ratio: number): number {
  for (const k of SPLIT_FACTORS) {
    if (Math.abs(ratio * k - 1) <= SPLIT_TOLERANCE) return 1 / k;
    if (Math.abs(ratio / k - 1) <= SPLIT_TOLERANCE) return k;
  }
  return 1;
}

export function cleanNavHistory(raw: { date: string; nav: string }[] | null | undefined): NavSeries {
  const byTime = new Map<number, { date: string; nav: number }>();
  for (const entry of raw ?? []) {
    const time = parseMfapiDate(entry?.date);
    if (!Number.isFinite(time) || byTime.has(time)) continue;
    byTime.set(time, { date: entry.date, nav: parseFloat(entry.nav) });
  }
  const all = [...byTime.entries()]
    .map(([time, entry]) => ({ time, ...entry }))
    .sort((a, b) => a.time - b.time);
  const closed = all.length > 0 && !(all[all.length - 1].nav > 0);

  // A NAV of 0 or blank is not a price (it shows up after maturity and for
  // segregated portfolios), so it never takes part in a return.
  const points: NavPoint[] = all.filter((p) => p.nav > 0);

  // Walk back from the newest NAV, scaling everything before each split so a
  // return across the split compares like with like.
  const rawNavs = points.map((p) => p.nav);
  let multiplier = 1;
  for (let i = points.length - 1; i > 0; i--) {
    multiplier *= splitAdjustment(rawNavs[i] / rawNavs[i - 1]);
    if (multiplier !== 1) points[i - 1].nav = Number((rawNavs[i - 1] * multiplier).toFixed(6));
  }

  return { points, closed };
}

// Same calendar date `months` earlier, clamped to the end of shorter months
// (31 Mar minus 1 month is 28/29 Feb).
export function monthsBefore(time: number, months: number): number {
  const d = new Date(time);
  const year = d.getUTCFullYear();
  const month = d.getUTCMonth() - months;
  const lastDay = new Date(Date.UTC(year, month + 1, 0)).getUTCDate();
  return Date.UTC(year, month, Math.min(d.getUTCDate(), lastDay));
}

// Index of the last point on or before `time`, or -1 if there is none.
export function indexOnOrBefore(points: NavPoint[], time: number): number {
  let lo = 0;
  let hi = points.length - 1;
  let found = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (points[mid].time <= time) {
      found = mid;
      lo = mid + 1;
    } else {
      hi = mid - 1;
    }
  }
  return found;
}

const round2 = (value: number) => Number(value.toFixed(2));

export function computeTrailingReturns({ points, closed }: NavSeries, now = Date.now()): TrailingReturns {
  const none: TrailingReturns = {
    return1m: null, return3m: null, return6m: null, return1y: null,
    return3y: null, return5y: null, return10y: null,
  };
  const latest = points[points.length - 1];
  if (!latest || closed || now - latest.time > MAX_LATEST_NAV_AGE_DAYS * DAY_MS) return none;

  // Growth since the NAV on the same date `months` earlier. Null when the fund
  // is younger than that or the history has a hole there, so a young fund
  // never shows a since-launch figure labelled as a 1Y/3Y/5Y return.
  const growthSince = (months: number): number | null => {
    const startTime = monthsBefore(latest.time, months);
    const i = indexOnOrBefore(points, startTime);
    if (i < 0 || startTime - points[i].time > MAX_START_GAP_DAYS * DAY_MS) return null;
    return latest.nav / points[i].nav;
  };
  const absolute = (months: number) => {
    const growth = growthSince(months);
    return growth === null ? null : round2((growth - 1) * 100);
  };
  const annualised = (years: number) => {
    const growth = growthSince(years * 12);
    return growth === null ? null : round2((Math.pow(growth, 1 / years) - 1) * 100);
  };

  return {
    return1m: absolute(1),
    return3m: absolute(3),
    return6m: absolute(6),
    return1y: absolute(12),
    return3y: annualised(3),
    return5y: annualised(5),
    return10y: annualised(10),
  };
}
