#!/usr/bin/env bash
# Download the latest patch of each NCCL minor release (source tarball) into releases/<tag>/
# and save release notes (GitHub Release body + tag commit message) into releases/notes/<tag>.md
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/releases"
mkdir -p "$OUT/notes"

TAGS=(
  v1.3.4-1
  v2.3.7-1 v2.4.8-1 v2.5.7-1 v2.6.4-1 v2.7.8-1 v2.8.4-1 v2.9.9-1 v2.10.3-1
  v2.11.4-1 v2.12.12-1 v2.13.4-1 v2.14.3-1 v2.15.5-1 v2.16.5-1 v2.17.1-1
  v2.18.6-1 v2.19.4-1 v2.20.5-1 v2.21.5-1 v2.22.3-1 v2.23.4-1 v2.24.3-1
  v2.25.1-1 v2.26.6-1 v2.27.7-1 v2.28.9-1 v2.29.7-1 v2.30.7-1 v2.31.2-1 v2.32.7-1
)

for tag in "${TAGS[@]}"; do
  dest="$OUT/$tag"
  if [ ! -d "$dest" ]; then
    echo "==> $tag"
    tmp="$(mktemp -d)"
    curl -sSL "https://github.com/NVIDIA/nccl/archive/refs/tags/$tag.tar.gz" -o "$tmp/src.tar.gz"
    mkdir -p "$dest"
    tar -xzf "$tmp/src.tar.gz" -C "$dest" --strip-components=1
    rm -rf "$tmp"
  fi
  notes="$OUT/notes/$tag.md"
  if [ ! -s "$notes" ]; then
    {
      echo "# NCCL $tag"
      echo
      echo "## Tag commit message"
      echo
      gh api "repos/NVIDIA/nccl/commits/$tag" --jq '.commit.committer.date + "\n\n" + .commit.message' || true
      echo
      echo "## GitHub release notes"
      echo
      gh api "repos/NVIDIA/nccl/releases/tags/$tag" --jq '.body' 2>/dev/null || echo "(no GitHub release entry)"
    } > "$notes"
  fi
done
echo "done"
