// Fund return as shown in the app: "+12.3%", "-4.5%", or "—" when there is no
// value (for example a fund younger than the period). The API sends returns
// as numbers or numeric strings.
export function formatReturn(value: number | string | null | undefined): string {
  const num = value == null || value === "" ? NaN : Number(value);
  if (!Number.isFinite(num)) return "—";
  return `${num >= 0 ? "+" : ""}${num.toFixed(1)}%`;
}

// Green for gains, red for losses, grey when there is no value.
export function returnColor(value: number | string | null | undefined): string {
  const num = value == null || value === "" ? NaN : Number(value);
  if (!Number.isFinite(num)) return "rgba(255, 255, 255, 0.38)";
  return num >= 0 ? "#4ade80" : "#f87171";
}
