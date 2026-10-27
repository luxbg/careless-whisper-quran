// Upstash Redis over REST (env injected by the Vercel Upstash integration)
const URL_ = process.env.KV_REST_API_URL || process.env.UPSTASH_REDIS_REST_URL;
const TOK = process.env.KV_REST_API_TOKEN || process.env.UPSTASH_REDIS_REST_TOKEN;
export async function kv(...cmd) {
  const r = await fetch(URL_, { method: "POST", headers: { Authorization: `Bearer ${TOK}` }, body: JSON.stringify(cmd) });
  return (await r.json()).result;
}
export const KINDS = ["status", "billing", "session"];
