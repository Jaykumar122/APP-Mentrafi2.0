import { Request, Response, NextFunction } from "express";
import jwt from "jsonwebtoken";

export interface AuthRequest extends Request {
  userId?: number;
}

// One source for the signing key, used by both jwt.sign (routes/auth.ts) and
// jwt.verify below. They used to disagree: signin fell back to a secret
// hardcoded in the repo while this middleware passed process.env.JWT_SECRET
// straight through, so with JWT_SECRET unset signin handed out tokens that
// every protected route then rejected with 401 — and anyone holding the source
// could mint a token for any user id. Missing config now fails loudly instead.
export function getJwtSecret(): string {
  const secret = process.env.JWT_SECRET;
  if (!secret) {
    throw new Error("JWT_SECRET is not set — refusing to issue or accept tokens");
  }
  return secret;
}

export function authenticateToken(req: AuthRequest, res: Response, next: NextFunction) {
  const authHeader = req.headers.authorization;
  const token = authHeader?.startsWith("Bearer ") ? authHeader.slice(7) : null;

  if (!token) {
    return res.status(401).json({ error: "No token provided" });
  }

  try {
    const decoded = jwt.verify(token, getJwtSecret()) as { id: number; email: string };
    req.userId = decoded.id; // matches signin's jwt.sign({ id, email }, ...)
    next();
  } catch (err) {
    return res.status(401).json({ error: "Invalid or expired token" });
  }
}