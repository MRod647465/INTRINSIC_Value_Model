// Cloudflare Worker: lets the valuation site start a one-ticker build without exposing a GitHub token.
// Secrets (set in the Cloudflare dashboard, never in code):
//   GITHUB_TOKEN  - fine-grained token, Actions: read & write, on INTRINSIC_Value_Model only
// Variables:
//   REPO          - "MRod647465/INTRINSIC_Value_Model"
//   SITE_ORIGIN   - "https://mrod647465.github.io"
//   WORKFLOW      - "build-report.yml"

const TICKER_RE = /^[A-Z]{1,5}(\.[A-Z])?$/;
const FRESH_MS = 24 * 60 * 60 * 1000;   // reuse a report built in the last 24 hours
const COOLDOWN_MS = 10 * 60 * 1000;     // at most one new build per ticker every 10 minutes

const lastBuild = new Map();            // per-instance throttle (best effort)

function cors(env) {
  return {
    "Access-Control-Allow-Origin": env.SITE_ORIGIN,
    "Access-Control-Allow-Methods": "GET, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type",
    "Content-Type": "application/json",
  };
}

const json = (env, body, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: cors(env) });

export default {
  async fetch(request, env) {
    if (request.method === "OPTIONS") return new Response(null, { headers: cors(env) });
    if (request.method !== "GET") return json(env, { error: "method not allowed" }, 405);

    const url = new URL(request.url);
    if (url.pathname !== "/build") return json(env, { error: "not found" }, 404);

    const ticker = (url.searchParams.get("t") || "").toUpperCase().trim();
    if (!TICKER_RE.test(ticker)) return json(env, { error: "enter a valid US ticker, e.g. AAPL" }, 400);

    // 1. Already built recently? Return it.
    const dataUrl = `${env.SITE_ORIGIN}/${env.REPO.split("/")[1]}/data/${ticker}.json`;
    try {
      const r = await fetch(dataUrl, { cache: "no-store" });
      if (r.ok) {
        const data = await r.json();
        const built = Date.parse(data.generated_at || "");
        if (built && Date.now() - built < FRESH_MS) return json(env, { status: "ready" });
      }
    } catch (_) { /* fall through to a build */ }

    // 2. Throttle repeat requests for the same ticker.
    const last = lastBuild.get(ticker) || 0;
    if (Date.now() - last < COOLDOWN_MS) return json(env, { status: "building", note: "already queued recently" });

    // 3. Start the workflow for this one ticker.
    const res = await fetch(
      `https://api.github.com/repos/${env.REPO}/actions/workflows/${env.WORKFLOW}/dispatches`,
      {
        method: "POST",
        headers: {
          Authorization: `Bearer ${env.GITHUB_TOKEN}`,
          Accept: "application/vnd.github+json",
          "User-Agent": "intrinsic-value-relay",
          "X-GitHub-Api-Version": "2022-11-28",
        },
        body: JSON.stringify({ ref: "main", inputs: { ticker } }),
      },
    );
    if (!res.ok) return json(env, { status: "error", error: `could not start build (${res.status})` }, 502);

    lastBuild.set(ticker, Date.now());
    return json(env, { status: "building" });
  },
};
