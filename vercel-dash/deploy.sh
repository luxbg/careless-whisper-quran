#!/usr/bin/env bash
# Deploy the dashboard to Vercel: copies vast/dashboard_full.html in as index.html (no WebSocket there; it polls).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p public && cp ../vast/dashboard_full.html public/index.html
vercel deploy --prod --yes
