#!/usr/bin/env bash
# Build the web app and publish web/dist to the gh-pages branch (GitHub Pages).
# Usage: scripts/deploy-pages.sh [remote]   (default remote: origin)
set -euo pipefail
cd "$(dirname "$0")/.."
REMOTE="${1:-origin}"
URL="$(git remote get-url "$REMOTE")"
REV="$(git rev-parse --short HEAD)"

(cd web && npm run build)

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
cp -R web/dist/. "$TMP"
touch "$TMP/.nojekyll" # serve files as-is (no Jekyll processing)
cd "$TMP"
git init -q -b gh-pages
git add -A
git commit -q -m "Deploy ${REV}"
git push -f "$URL" gh-pages
echo "Deployed ${REV} to gh-pages"
