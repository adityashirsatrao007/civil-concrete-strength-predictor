#!/usr/bin/env bash
# Deploys the Gradio demo to Hugging Face Spaces.
# Requires a Hugging Face token with "write" access (HF_TOKEN or the auto-loaded
# one in ~/.config/global-apikeys/keys.env) AND, as of 2026, a PRO subscription:
# https://huggingface.co/pro  (Gradio/Docker Spaces on the free cpu-basic tier
# are no longer free — the API replies HTTP 402 without PRO).
#
#   bash hf_space/deploy.sh
set -euo pipefail

SPACE_USER="adityashirsatrao007"
SPACE_NAME="civil-concrete-strength-predictor"
SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SRC")"
WORK="${HOME}/Desktop/Downloads/hf-space-${SPACE_NAME}"
URL="https://huggingface.co/spaces/${SPACE_USER}/${SPACE_NAME}"

if [ -z "${HF_TOKEN:-}" ] && [ -f "${HOME}/.config/global-apikeys/keys.env" ]; then
  # shellcheck disable=SC1090
  source "${HOME}/.config/global-apikeys/keys.env"
fi
if [ -z "${HF_TOKEN:-}" ]; then
  echo "ERROR: HF_TOKEN not set. Export it or add it to ~/.config/global-apikeys/keys.env" >&2
  exit 1
fi

echo ">> [1/4] Ensuring the Space exists..."
CREATE_RESPONSE=$(curl -s -X POST "https://huggingface.co/api/repos/create" \
  -H "Authorization: Bearer ${HF_TOKEN}" \
  -H "Content-Type: application/json" \
  -d "{\"type\":\"space\",\"name\":\"${SPACE_NAME}\",\"sdk\":\"gradio\"}")
echo "$CREATE_RESPONSE" | python3 -c "import sys,json; d=json.load(sys.stdin); print('   Space:', d.get('name','(created or already exists)'), '| sdk:', d.get('sdk','?'))" \
  || echo "$CREATE_RESPONSE" | grep -q '"error"' \
  && echo "$CREATE_RESPONSE" | python3 -c "import sys,json; print('   API:', json.load(sys.stdin).get('error'))" \
  || echo "   (Space may already exist)"

echo ">> [2/4] Cloning Space repo to $WORK ..."
rm -rf "$WORK"
git clone "https://${SPACE_USER}:${HF_TOKEN}@huggingface.co/spaces/${SPACE_USER}/${SPACE_NAME}" "$WORK"
cd "$WORK"
git config user.email "adityashirsatrao007@users.noreply.github.com"
git config user.name "aditya"

echo ">> [3/4] Copying app + trained artifacts..."
cp "$SRC"/app.py "$SRC"/requirements.txt "$SRC"/README.md .
cp "$ROOT"/model/model.pkl "$ROOT"/model/scaler.pkl "$ROOT"/model/feature_columns.pkl "$ROOT"/model/metrics.json .
cp "$ROOT"/static/scatter.png "$ROOT"/static/importance.png .
ls -1

echo ">> [4/4] Committing and pushing..."
git add -A
git commit -m "deploy concrete strength predictor demo (R2=0.91)" -q
git remote set-url origin "https://huggingface.co/spaces/${SPACE_USER}/${SPACE_NAME}"
git push -q

echo ""
echo "DONE. Live at: ${URL}"
echo "The Space is building now (2-5 min). Check status at: ${URL}"
