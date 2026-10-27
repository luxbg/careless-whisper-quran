// POST /api/push?k=status|billing|session  (header x-push-token), body = the JSON
import { kv, KINDS } from "./_kv.js";
export default async function handler(req, res) {
  if (req.method !== "POST") return res.status(405).end();
  if (!process.env.PUSH_TOKEN || req.headers["x-push-token"] !== process.env.PUSH_TOKEN) return res.status(401).end();
  const k = req.query.k;
  if (!KINDS.includes(k)) return res.status(400).end();
  const body = typeof req.body === "string" ? req.body : JSON.stringify(req.body);
  if (body.length > 500000) return res.status(413).end();
  await kv("SET", `dash:${k}`, body, "EX", 7 * 86400);
  res.status(204).end();
}
