# Build relay

Lets the valuation site start a one-ticker build. The GitHub token lives only in Cloudflare.

## Setup (once)
1. Create a free Cloudflare account and install Wrangler (`npm install -g wrangler`), then run `wrangler login`.
2. In `worker/`, run `wrangler deploy`. Note the URL it prints (e.g. `https://intrinsic-build-relay.<you>.workers.dev`).
3. Create a GitHub fine-grained token: Repository access = only `INTRINSIC_Value_Model`; Permissions = Actions: Read and write.
4. Store it: `wrangler secret put GITHUB_TOKEN` and paste the token.
5. In `docs/index.html`, set `RELAY_URL` to the Worker URL from step 2.

## Test
`curl "https://<worker-url>/build?t=AAPL"` should return `{"status":"ready"}` or `{"status":"building"}`.
