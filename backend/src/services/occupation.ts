// Profile setup used to save the option id "job" when the default was kept.
export function occupationLabel(value: string | null | undefined): string | null {
  return value === "job" ? "Doing Job / Salaried" : value ?? null;
}
