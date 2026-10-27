// GET /api/get?k=status|billing|session -> last pushed JSON
import { kv, KINDS } from "./_kv.js";
export default async function handler(req, res) {
  const k = req.query.k;
  if (!KINDS.includes(k)) return res.status(400).end();
  const v = await kv("GET", `dash:${k}`);
  res.setHeader("Cache-Control", "no-store");
  res.setHeader("Content-Type", "application/json");
  res.status(v ? 200 : 404).send(v || "null");
}
