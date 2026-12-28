// src/services/fundSync.ts
import pool from "../config/db";
import { classifyFund } from "./fundCategory";
import { cleanNavHistory, computeTrailingReturns } from "./fundReturns";
import { recordNavHistory } from "./navHistory";

const MFAPI_BASE = "https://api.mfapi.in/mf";

// mfapi.in allows 300 requests per minute per IP and answers HTTP 429 above
// that. It also stalls requests when one client keeps many open at once.
// Every request to it goes through mfapiGetJson(), which keeps at most
// MFAPI_MAX_IN_FLIGHT open and starts at most MFAPI_REQUESTS_PER_MINUTE,
// leaving room for the app's own calls (the NAV chart route also uses mfapi.in).
const MFAPI_MAX_IN_FLIGHT = 4;
const MFAPI_REQUESTS_PER_MINUTE = 200;
const MFAPI_SPACING_MS = 60_000 / MFAPI_REQUESTS_PER_MINUTE;
const MFAPI_TIMEOUT_MS = 20_000;
const MFAPI_MAX_ATTEMPTS = 3;
let mfapiInFlight = 0;
const mfapiWaiting: (() => void)[] = [];
let nextMfapiStart = 0;

// Returns the parsed JSON body, or null if mfapi.in answered with an error status.
async function mfapiGetJson(path = ""): Promise<any> {
  // Wait for an open slot; a finished request hands its slot to the next in line.
  if (mfapiInFlight < MFAPI_MAX_IN_FLIGHT) mfapiInFlight++;
  else await new Promise<void>((resolve) => mfapiWaiting.push(resolve));

  try {
    for (let attempt = 1; ; attempt++) {
      // Space request starts out evenly instead of bursting.
      const now = Date.now();
      const start = Math.max(now, nextMfapiStart);
      nextMfapiStart = start + MFAPI_SPACING_MS;
      if (start > now) await new Promise((resolve) => setTimeout(resolve, start - now));

      const res = await fetch(`${MFAPI_BASE}${path}`, { signal: AbortSignal.timeout(MFAPI_TIMEOUT_MS) });
      if (res.ok) return await res.json();
      await res.body?.cancel();
      if (res.status !== 429 || attempt === MFAPI_MAX_ATTEMPTS) return null;

      // Still rate limited (e.g. another program on this IP is also calling
      // mfapi.in): hold every request until the limit window has passed.
      const retryAfterSeconds = Number(res.headers.get("retry-after"));
      const pauseMs = retryAfterSeconds > 0 ? retryAfterSeconds * 1000 : 60_000;
      nextMfapiStart = Math.max(nextMfapiStart, Date.now() + pauseMs);
    }
  } finally {
    const next = mfapiWaiting.shift();
    if (next) next();
    else mfapiInFlight--;
  }
}

let isSyncing = false;
export function isSyncRunning() {
  return isSyncing;
}

function detectPlanType(name: string): { planType: string; optionType: string } {
  const n = name.toLowerCase();
  return {
    planType: n.includes("direct") ? "Direct" : "Regular",
    optionType: n.includes("idcw") || n.includes("dividend") ? "IDCW" : "Growth",
  };
}

function toPostgresDate(mfapiDate: string): string {
  const [d, m, y] = mfapiDate.split("-");
  return `${y}-${m}-${d}`;
}

// Earliest entry in NAV history is the fund's launch/inception date proxy.
// MFapi returns history newest-first, so the earliest is the last element.
function extractLaunchDate(navHistory: { date: string; nav: string }[]): string | null {
  if (!navHistory.length) return null;
  const earliest = navHistory[navHistory.length - 1];
  return toPostgresDate(earliest.date);
}

export class FundNotFoundError extends Error {}

export async function syncScheme(schemeCode: number) {
  const json = await mfapiGetJson(`/${schemeCode}`);
  if (!json) throw new Error(`MFapi fetch failed for ${schemeCode}`);

  // mfapi.in answers 200 with an empty meta/data for a scheme code it does not
  // know. Defaulting the name to "Unknown Fund" wrote a placeholder row into
  // funds for any code asked about, and that row then satisfied the "does this
  // fund exist?" check in the SIP and invest routes.
  const name: string = String(json.meta?.scheme_name ?? "").trim();
  if (!name) throw new FundNotFoundError(`MFapi has no scheme named for ${schemeCode}`);

  const fundHouse: string | null = json.meta?.fund_house ?? null;
  const navHistory = json.data ?? [];
  const latestNav = navHistory[0] ? parseFloat(navHistory[0].nav) : null;
  const latestDate = navHistory[0]?.date ? toPostgresDate(navHistory[0].date) : null;
  const launchDate = extractLaunchDate(navHistory);
  const { category, subcategory } = classifyFund(name);
  const { planType, optionType } = detectPlanType(name);
  const returns = computeTrailingReturns(cleanNavHistory(navHistory));

  await pool.query(
    `INSERT INTO funds (scheme_code, name, category, subcategory, nav, nav_date, one_year_return, plan_type, option_type, fund_house, launch_date, updated_at)
     VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, NOW())
     ON CONFLICT (scheme_code) DO UPDATE SET
       name = EXCLUDED.name,
       -- mfapi.in has no SEBI category; keep the label from the official AMFI sync and
       -- only fill it in when it is still a generic placeholder.
       category = CASE WHEN funds.subcategory IN ('Diversified', 'General') THEN EXCLUDED.category ELSE funds.category END,
       subcategory = CASE WHEN funds.subcategory IN ('Diversified', 'General') THEN EXCLUDED.subcategory ELSE funds.subcategory END,
       nav = EXCLUDED.nav, nav_date = EXCLUDED.nav_date, one_year_return = EXCLUDED.one_year_return,
       plan_type = EXCLUDED.plan_type, option_type = EXCLUDED.option_type,
       fund_house = EXCLUDED.fund_house, launch_date = EXCLUDED.launch_date,
       updated_at = NOW()`,
    [schemeCode, name, category, subcategory, latestNav, latestDate, returns.return1y, planType, optionType, fundHouse, launchDate]
  );

  // Only the latest few days: the full series of ~38,000 schemes would be millions of rows.
  await recordNavHistory(
    navHistory.slice(0, 5).map((h: { date: string; nav: string }) => ({
      schemeCode, nav: parseFloat(h.nav), navDate: toPostgresDate(h.date),
    }))
  );

  await pool.query(
    `INSERT INTO fund_performance (scheme_code, return_1m, return_3m, return_6m, return_1y, return_3y, return_5y, return_10y, updated_at)
     VALUES ($1, $2, $3, $4, $5, $6, $7, $8, NOW())
     ON CONFLICT (scheme_code) DO UPDATE SET
       return_1m = EXCLUDED.return_1m, return_3m = EXCLUDED.return_3m, return_6m = EXCLUDED.return_6m,
       return_1y = EXCLUDED.return_1y, return_3y = EXCLUDED.return_3y, return_5y = EXCLUDED.return_5y,
       return_10y = EXCLUDED.return_10y,
       updated_at = NOW()`,
    [schemeCode, returns.return1m, returns.return3m, returns.return6m, returns.return1y, returns.return3y, returns.return5y, returns.return10y]
  );
}

async function fetchLatestNav(schemeCode: number): Promise<{
  schemeCode: number; name: string; nav: number; navDate: string; planType: string; optionType: string;
} | null> {
  const json = await mfapiGetJson(`/${schemeCode}/latest`);
  if (!json) return null;
  const entry = json.data?.[0];
  if (!entry) return null;

  // Same reason as syncScheme: never upsert a nameless placeholder row.
  const name = String(json.meta?.scheme_name ?? "").trim();
  if (!name) return null;

  const { planType, optionType } = detectPlanType(name);

  return {
    schemeCode,
    name,
    nav: parseFloat(entry.nav),
    navDate: toPostgresDate(entry.date),
    planType,
    optionType,
  };
}

export const STARTER_SCHEME_CODES = [
  118955, 125497, 120586, 120510, 120847, 118663,
];

export async function seedStarterFunds() {
  for (const code of STARTER_SCHEME_CODES) {
    try {
      await syncScheme(code);
      console.log(`✅ Synced scheme ${code}`);
    } catch (err) {
      console.error(`Failed to sync scheme ${code}:`, err);
    }
    await new Promise((resolve) => setTimeout(resolve, 800));
  }
}

// Fetches the master scheme list — no filtering, includes all plan/option
// variants (Direct/Regular, Growth/IDCW). Deduped by schemeCode only.
export async function fetchAllDirectGrowthSchemes(): Promise<{ schemeCode: number; schemeName: string }[]> {
  const all: { schemeCode: number; schemeName: string }[] | null = await mfapiGetJson();
  if (!all) throw new Error("Failed to fetch scheme master list");

  const seen = new Set<number>();
  return all.filter((s) => {
    if (seen.has(s.schemeCode)) return false;
    seen.add(s.schemeCode);
    return true;
  });
}

export async function syncAllFundsFast() {
  if (isSyncing) {
    console.log("⚠️ Sync already in progress, skipping duplicate trigger.");
    return;
  }
  isSyncing = true;
  const startTime = Date.now();

  try {
    const schemes = await fetchAllDirectGrowthSchemes();
    console.log(`Found ${schemes.length} schemes to sync (fast mode)`);

    const BATCH_SIZE = 20;
    let done = 0;
    const failedSchemes: typeof schemes = [];

    for (let i = 0; i < schemes.length; i += BATCH_SIZE) {
      const batch = schemes.slice(i, i + BATCH_SIZE);
      const results = await Promise.allSettled(batch.map((s) => fetchLatestNav(s.schemeCode)));

      const rawRows: NonNullable<Awaited<ReturnType<typeof fetchLatestNav>>>[] = [];
      results.forEach((r, idx) => {
        if (r.status === "fulfilled" && r.value !== null) {
          rawRows.push(r.value);
        } else {
          failedSchemes.push(batch[idx]);
        }
      });

      const seen = new Set<number>();
      const validRows = rawRows.filter((row) => {
        if (seen.has(row.schemeCode)) return false;
        seen.add(row.schemeCode);
        return true;
      });

      if (validRows.length > 0) {
        const valuePlaceholders = validRows
          .map((_, idx) => {
            const base = idx * 8;
            return `($${base + 1}, $${base + 2}, $${base + 3}, $${base + 4}, $${base + 5}, $${base + 6}, $${base + 7}, $${base + 8}, NOW())`;
          })
          .join(", ");

        const queryValues = validRows.flatMap((row) => [
          row.schemeCode,
          row.name,
          row.nav,
          row.navDate,
          classifyFund(row.name).category,
          classifyFund(row.name).subcategory,
          row.planType,
          row.optionType,
        ]);

        await pool.query(
          `INSERT INTO funds (scheme_code, name, nav, nav_date, category, subcategory, plan_type, option_type, updated_at)
           VALUES ${valuePlaceholders}
           ON CONFLICT (scheme_code) DO UPDATE SET
             name = EXCLUDED.name,
             nav = EXCLUDED.nav,
             nav_date = EXCLUDED.nav_date,
             plan_type = EXCLUDED.plan_type,
             option_type = EXCLUDED.option_type,
             updated_at = NOW()`,
          queryValues
        );
        await recordNavHistory(validRows);
      }

      done += batch.length;
      if (done % 200 === 0 || done === schemes.length) {
        console.log(`Progress: ${done}/${schemes.length} (${failedSchemes.length} failed so far)`);
      }
    }

    let finalFailed = failedSchemes.length;
    if (failedSchemes.length > 0) {
      console.log(`Retrying ${failedSchemes.length} failed schemes...`);
      const RETRY_BATCH = 5;
      const stillFailed: typeof schemes = [];

      for (let i = 0; i < failedSchemes.length; i += RETRY_BATCH) {
        const batch = failedSchemes.slice(i, i + RETRY_BATCH);
        const results = await Promise.allSettled(batch.map((s) => fetchLatestNav(s.schemeCode)));
        const rows = results
          .map((r) => (r.status === "fulfilled" ? r.value : null))
          .filter((r): r is NonNullable<typeof r> => r !== null);

        for (const row of rows) {
          await pool.query(
            `INSERT INTO funds (scheme_code, name, nav, nav_date, category, subcategory, plan_type, option_type, updated_at)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, NOW())
             ON CONFLICT (scheme_code) DO UPDATE SET
               name = EXCLUDED.name, nav = EXCLUDED.nav, nav_date = EXCLUDED.nav_date,
               plan_type = EXCLUDED.plan_type, option_type = EXCLUDED.option_type, updated_at = NOW()`,
            [row.schemeCode, row.name, row.nav, row.navDate, classifyFund(row.name).category,
             classifyFund(row.name).subcategory, row.planType, row.optionType]
          );
          await recordNavHistory([row]);
        }

        results.forEach((r, idx) => {
          if (r.status !== "fulfilled" || r.value === null) stillFailed.push(batch[idx]);
        });

        await new Promise((r) => setTimeout(r, 500));
      }

      finalFailed = stillFailed.length;
      console.log(`Retry recovered ${failedSchemes.length - finalFailed} schemes; ${finalFailed} still failed.`);
    }

    const seconds = ((Date.now() - startTime) / 1000).toFixed(1);
    console.log(`✅ Fast sync complete in ${seconds}s. ${schemes.length - finalFailed} succeeded, ${finalFailed} failed.`);
  } finally {
    isSyncing = false;
  }
}

// ---------------------------------------------------------------------------
// SLOW full sync: fetches complete NAV history per fund, needed to (re)compute
// multi-period returns (now incl. 10Y) and derive fund_house/launch_date.
// BATCH_SIZE 8 (lower than fast sync since payloads are heavier) + a gentler
// retry pass for anything that failed the first time.
// ---------------------------------------------------------------------------
export async function syncAllFunds() {
  if (isSyncing) {
    console.log("⚠️ Sync already in progress, skipping duplicate trigger.");
    return;
  }
  isSyncing = true;
  const startTime = Date.now();

  try {
    const schemes = await fetchAllDirectGrowthSchemes();
    console.log(`Found ${schemes.length} schemes to sync (full mode)`);

    const BATCH_SIZE = 8;
    let done = 0;
    const failedSchemes: typeof schemes = [];

    for (let i = 0; i < schemes.length; i += BATCH_SIZE) {
      const batch = schemes.slice(i, i + BATCH_SIZE);
      const results = await Promise.allSettled(batch.map((s) => syncScheme(s.schemeCode)));
      results.forEach((r, idx) => {
        if (r.status === "rejected") failedSchemes.push(batch[idx]);
      });
      done += batch.length;
      if (done % 200 === 0 || done === schemes.length) {
        console.log(`Progress: ${done}/${schemes.length} (${failedSchemes.length} failed so far)`);
      }
    }

    let finalFailed = failedSchemes.length;
    if (failedSchemes.length > 0) {
      console.log(`Retrying ${failedSchemes.length} failed schemes...`);
      const RETRY_BATCH = 3;
      const stillFailed: typeof schemes = [];

      for (let i = 0; i < failedSchemes.length; i += RETRY_BATCH) {
        const batch = failedSchemes.slice(i, i + RETRY_BATCH);
        const results = await Promise.allSettled(batch.map((s) => syncScheme(s.schemeCode)));
        results.forEach((r, idx) => {
          if (r.status === "rejected") stillFailed.push(batch[idx]);
        });
        await new Promise((r) => setTimeout(r, 500));
      }

      finalFailed = stillFailed.length;
      console.log(`Retry recovered ${failedSchemes.length - finalFailed} schemes; ${finalFailed} still failed.`);
    }

    const seconds = ((Date.now() - startTime) / 1000).toFixed(1);
    console.log(`✅ Full sync complete in ${seconds}s. ${schemes.length - finalFailed} succeeded, ${finalFailed} failed.`);
  } finally {
    isSyncing = false;
  }
}