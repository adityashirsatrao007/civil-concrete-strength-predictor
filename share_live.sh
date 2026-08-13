#!/usr/bin/env bash
# share_live.sh — start the app and give it a free, temporary public URL.
#
# Uses a Cloudflare "quick tunnel" — no account or signup needed.
# The URL stays live only while this terminal window stays open, so it is ideal
# for sharing your screen with students/evaluators during a class or interview.
#
#   bash share_live.sh
#
# (Install cloudflared first:  https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/
#  or one-liners:  Windows: winget install cloudflare.cloudflared   Linux: snap install cloudflared   macOS: brew install cloudflared)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo ">> Starting the app on http://localhost:5000 ..."
python "$ROOT/app.py" &
APP_PID=$!
trap 'echo; echo ">> Stopping the app (tunnel player closed)."; kill "$APP_PID" 2>/dev/null || true' EXIT INT TERM

sleep 3

echo ">> Creating a temporary public link (Cloudflare quick tunnel)..."
echo "   Share this URL — it stays alive ONLY while this window is open:"
cloudflared tunnel --no-autoupdate --url http://localhost:5000