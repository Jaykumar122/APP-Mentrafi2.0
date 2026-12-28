export interface PasswordContext {
  name?: string;
  email?: string;
}

export interface PasswordRuleStatus {
  id: string;
  label: string;
  passed: boolean;
}

const WEAK_TERMS = ["password", "mentrafi", "qwerty", "asdf", "zxcv", "admin", "welcome"];

function hasSequentialRun(password: string): boolean {
  const lower = password.toLowerCase();
  for (let i = 0; i <= lower.length - 4; i++) {
    const codes = [
      lower.charCodeAt(i),
      lower.charCodeAt(i + 1),
      lower.charCodeAt(i + 2),
      lower.charCodeAt(i + 3),
    ];
    const allAlnum = codes.every(
      (c) => (c >= 48 && c <= 57) || (c >= 97 && c <= 122)
    );
    if (!allAlnum) continue;

    const diff1 = codes[1] - codes[0];
    const diff2 = codes[2] - codes[1];
    const diff3 = codes[3] - codes[2];
    if ((diff1 === 1 || diff1 === -1) && diff2 === diff1 && diff3 === diff1) {
      return true;
    }
  }
  return false;
}

function containsPersonalInfo(password: string, context?: PasswordContext): boolean {
  if (!context) return false;
  const lower = password.toLowerCase();

  const emailLocal = context.email?.trim().toLowerCase().split("@")[0] ?? "";
  if (emailLocal.length >= 3 && lower.includes(emailLocal)) {
    return true;
  }

  const nameTokens = (context.name ?? "")
    .trim()
    .toLowerCase()
    .split(/\s+/)
    .filter((t) => t.length >= 3);
  return nameTokens.some((token) => lower.includes(token));
}

export function validateStrongPassword(
  password: string,
  context?: PasswordContext
): string | null {
  if (typeof password !== "string" || password.length < 8) {
    return "Password must be at least 8 characters long.";
  }
  if (password.length > 72) {
    return "Password must be 72 characters or fewer.";
  }
  if (/\s/.test(password)) {
    return "Password cannot contain spaces.";
  }
  if (!/[A-Z]/.test(password)) {
    return "Password must include at least one uppercase letter.";
  }
  if (!/[a-z]/.test(password)) {
    return "Password must include at least one lowercase letter.";
  }
  if (!/\d/.test(password)) {
    return "Password must include at least one number.";
  }
  if (!/[^A-Za-z0-9\s]/.test(password)) {
    return "Password must include at least one special character (e.g. @, #, !, $).";
  }
  if (/(.)\1\1/.test(password)) {
    return "Password cannot repeat the same character 3 or more times in a row.";
  }
  if (hasSequentialRun(password)) {
    return "Password cannot contain simple sequences like 1234 or abcd.";
  }

  const lower = password.toLowerCase();
  if (WEAK_TERMS.some((term) => lower.includes(term))) {
    return "Password is too predictable; please avoid common words.";
  }
  if (containsPersonalInfo(password, context)) {
    return "Password cannot contain your name or email.";
  }

  return null;
}

export function getPasswordRuleChecks(
  password: string,
  context?: PasswordContext
): PasswordRuleStatus[] {
  const lower = password.toLowerCase();
  const hasMinLen = password.length >= 8 && password.length <= 72 && !/\s/.test(password);
  const hasCase = /[A-Z]/.test(password) && /[a-z]/.test(password);
  const hasNumAndSym = /\d/.test(password) && /[^A-Za-z0-9\s]/.test(password);
  const notPredictable =
    password.length > 0 &&
    !/(.)\1\1/.test(password) &&
    !hasSequentialRun(password) &&
    !WEAK_TERMS.some((term) => lower.includes(term)) &&
    !containsPersonalInfo(password, context);

  return [
    { id: "len", label: "8+ chars, no spaces", passed: hasMinLen },
    { id: "case", label: "Upper & lowercase", passed: hasCase },
    { id: "sym", label: "Number & symbol", passed: hasNumAndSym },
    { id: "unique", label: "No 1234 / repeats / name", passed: notPredictable },
  ];
}
