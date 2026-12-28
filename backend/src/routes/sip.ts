// src/routes/sip.ts
import { Router } from "express";
import pool from "../config/db";
import { authenticateToken, AuthRequest } from "../middleware/auth";
import { cancelSIP, createSIP, getSIPsForUser, pauseSIP, resumeSIP, updateSIP } from "../services/sip";

const router = Router();

// A non-numeric :id reached Postgres as NaN and came back as a 500; the caller
// sent a bad path, so answer 400.
function parseSipId(raw: unknown): number | null {
  const id = Number(raw);
  return Number.isInteger(id) && id > 0 ? id : null;
}

// ---------------------------------------------------------------------------
// GET /api/sip — active + paused SIPs for the logged-in user, plus summary
// totals for the dashboard header (monthly SIP total, total invested).
// ---------------------------------------------------------------------------
router.get("/", authenticateToken, async (req: AuthRequest, res) => {
  try {
    const sips = await getSIPsForUser(req.userId!);
    const activeSIPs = sips.filter((s) => s.status === "active");
    const pausedSIPs = sips.filter((s) => s.status === "paused");
    const completedSIPs = sips.filter((s) => s.status === "completed");

    const monthlySIPTotal = activeSIPs.reduce((sum, s) => sum + s.monthlyAmount, 0);
    const totalInvested = sips.reduce((sum, s) => sum + s.totalInvested, 0);

    res.json({
      activeSIPs,
      pausedSIPs,
      completedSIPs,
      monthlySIPTotal: Number(monthlySIPTotal.toFixed(2)),
      totalInvested: Number(totalInvested.toFixed(2)),
    });
  } catch (err: any) {
    console.error("GET /api/sip failed:", err);
    res.status(500).json({ error: `Failed to fetch SIPs: ${err.message ?? "unknown error"}` });
  }
});

// ---------------------------------------------------------------------------
// POST /api/sip — start a new SIP mandate.
// body: { schemeCode, monthlyAmount, installmentDay?, totalInstallments? }
// ---------------------------------------------------------------------------
router.post("/", authenticateToken, async (req: AuthRequest, res) => {
  try {
    const schemeCode = Number(req.body.schemeCode);
    const monthlyAmount = Number(req.body.monthlyAmount);
    const installmentDay = req.body.installmentDay != null ? Number(req.body.installmentDay) : 1;
    const totalInstallments = req.body.totalInstallments != null ? Number(req.body.totalInstallments) : 60;

    if (!schemeCode || !monthlyAmount || monthlyAmount <= 0) {
      return res.status(400).json({ error: "schemeCode and a positive monthlyAmount are required" });
    }

    const fundResult = await pool.query(`SELECT scheme_code, nav, is_active FROM funds WHERE scheme_code = $1`, [schemeCode]);
    if (fundResult.rows.length === 0) {
      return res.status(404).json({ error: "Fund not found" });
    }
    if (fundResult.rows[0].is_active === false) {
      return res.status(400).json({ error: "This fund is no longer active" });
    }
    // Same guard as POST /api/portfolio/invest: a mandate on a fund with no NAV
    // can never buy units, so every installment would fail silently forever.
    if (!(Number(fundResult.rows[0].nav) > 0)) {
      return res.status(400).json({ error: "Fund NAV unavailable, try again later" });
    }

    const sip = await createSIP(req.userId!, schemeCode, monthlyAmount, installmentDay, totalInstallments);
    res.status(201).json({ message: "SIP started", sip });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Failed to create SIP" });
  }
});

// ---------------------------------------------------------------------------
// PATCH /api/sip/:id — edit monthly amount / installment day / duration.
// ---------------------------------------------------------------------------
router.patch("/:id", authenticateToken, async (req: AuthRequest, res) => {
  try {
    const sipId = parseSipId(req.params.id);
    if (sipId === null) return res.status(400).json({ error: "Invalid SIP id" });

    const monthlyAmount = req.body.monthlyAmount != null ? Number(req.body.monthlyAmount) : undefined;
    // POST already rejects a non-positive amount; PATCH let one straight
    // through, so a SIP could be edited to a negative monthly amount.
    if (monthlyAmount !== undefined && !(monthlyAmount > 0)) {
      return res.status(400).json({ error: "monthlyAmount must be a positive number" });
    }

    const installmentDay = req.body.installmentDay != null ? Number(req.body.installmentDay) : undefined;
    if (installmentDay !== undefined && !Number.isFinite(installmentDay)) {
      return res.status(400).json({ error: "installmentDay must be a number" });
    }

    const totalInstallments = req.body.totalInstallments != null ? Number(req.body.totalInstallments) : undefined;
    if (totalInstallments !== undefined && !(totalInstallments >= 1)) {
      return res.status(400).json({ error: "totalInstallments must be at least 1" });
    }

    const updated = await updateSIP(req.userId!, sipId, {
      monthlyAmount,
      installmentDay,
      totalInstallments,
    });
    if (!updated) return res.status(404).json({ error: "SIP not found" });
    res.json({ message: "SIP updated", sip: updated });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Failed to update SIP" });
  }
});

// ---------------------------------------------------------------------------
// PATCH /api/sip/:id/pause
// ---------------------------------------------------------------------------
router.patch("/:id/pause", authenticateToken, async (req: AuthRequest, res) => {
  try {
    const sipId = parseSipId(req.params.id);
    if (sipId === null) return res.status(400).json({ error: "Invalid SIP id" });
    const updated = await pauseSIP(req.userId!, sipId);
    if (!updated) return res.status(404).json({ error: "Active SIP not found" });
    res.json({ message: "SIP paused", sip: updated });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Failed to pause SIP" });
  }
});

// ---------------------------------------------------------------------------
// PATCH /api/sip/:id/resume
// ---------------------------------------------------------------------------
router.patch("/:id/resume", authenticateToken, async (req: AuthRequest, res) => {
  try {
    const sipId = parseSipId(req.params.id);
    if (sipId === null) return res.status(400).json({ error: "Invalid SIP id" });
    const updated = await resumeSIP(req.userId!, sipId);
    if (!updated) return res.status(404).json({ error: "Paused SIP not found" });
    res.json({ message: "SIP resumed", sip: updated });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Failed to resume SIP" });
  }
});

// ---------------------------------------------------------------------------
// DELETE /api/sip/:id — cancel a SIP mandate.
// ---------------------------------------------------------------------------
router.delete("/:id", authenticateToken, async (req: AuthRequest, res) => {
  try {
    const sipId = parseSipId(req.params.id);
    if (sipId === null) return res.status(400).json({ error: "Invalid SIP id" });
    const cancelled = await cancelSIP(req.userId!, sipId);
    if (!cancelled) return res.status(404).json({ error: "SIP not found" });
    res.json({ message: "SIP cancelled" });
  } catch (err) {
    console.error(err);
    res.status(500).json({ error: "Failed to cancel SIP" });
  }
});

export default router;
