import pool from "../config/db";

// Feeds nav_history, which the portfolio's "today's change" is computed from.
export async function recordNavHistory(rows: { schemeCode: number; nav: number | null; navDate: string | null }[]) {
  const valid = rows.filter((r) => r.navDate && Number.isFinite(r.nav) && (r.nav as number) > 0);
  if (valid.length === 0) return;
  await pool.query(
    `INSERT INTO nav_history (scheme_code, nav, nav_date)
     SELECT * FROM UNNEST($1::int[], $2::numeric[], $3::date[])
     ON CONFLICT (scheme_code, nav_date) DO UPDATE SET nav = EXCLUDED.nav`,
    [valid.map((r) => r.schemeCode), valid.map((r) => r.nav), valid.map((r) => r.navDate)]
  );
}
