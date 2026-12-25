#!/usr/bin/env bash
# Fail if a built image contains local files or credentials.
#
# Usage: scripts/check-image.sh <image>
#
# Published images are public. This is the last line of defence behind the
# allowlist in .dockerignore; scripts/release.sh runs it before every push.
# It prints file names only, never the matching text.

set -euo pipefail
cd "$(dirname "$0")/.."

IMAGE="${1:?usage: $0 <image>}"
TOKEN_RE='"auth": *"[A-Za-z0-9+/=]{16,}"|gh[pousr]_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{22,}|hf_[A-Za-z0-9]{30,}|pypi-[A-Za-z0-9_-]{50,}|AKIA[0-9A-Z]{16}|BEGIN [A-Z ]*PRIVATE KEY'
status=0

# Every file in /app has to be in the repository, or be written by the build.
# One assignment per command: `set -e` then stops the script if docker fails.
files=$(docker run --rm --network none --user 0 --entrypoint find "$IMAGE" /app \
    ! -type d ! -name '*.pyc' ! -path /app/voxkitchen/_version.py -printf '%P\n')
[[ -n "$files" ]] || { echo "$IMAGE has no files in /app" >&2; exit 1; }
tracked=$(git ls-files)
unexpected=$(LC_ALL=C comm -23 <(LC_ALL=C sort <<<"$files") <(LC_ALL=C sort <<<"$tracked"))

secrets=$(docker run --rm --network none --user 0 --entrypoint sh "$IMAGE" -c '
    find / -xdev \( -path /proc -o -path /sys \) -prune -o \
        \( -path "*/.docker/*" -o -name .env -o -name .netrc -o -name .git-credentials \
           -o -name .pypirc -o -path "*/huggingface/token" -o -path "*/huggingface/stored_tokens" \
           -o -name settings.local.json \) -type f -print')
unexpected=$(sed '/^$/d' <<<"$unexpected"$'\n'"$secrets")
if [[ -n "$unexpected" ]]; then
    printf 'unexpected files in %s:\n%s\n' "$IMAGE" "$unexpected" >&2
    status=1
fi

# Installed packages ship example keys in their tests, so only look at our files.
matches=$(docker run --rm --network none --user 0 --entrypoint sh "$IMAGE" -c \
    "grep -rlE '$TOKEN_RE' /app /root /home /etc 2>/dev/null || true")
if [[ -n "$matches" ]]; then
    printf 'files in %s that look like they contain credentials:\n%s\n' "$IMAGE" "$matches" >&2
    status=1
fi

# Not `docker ... | grep -q`: grep exits at the first match, docker dies of
# SIGPIPE, and pipefail turns the match into "not found".
metadata=$(docker image inspect --format '{{json .Config}}' "$IMAGE"
    docker history --no-trunc --format '{{.CreatedBy}}' "$IMAGE")
if grep -qE "$TOKEN_RE" <<<"$metadata"; then
    echo "$IMAGE has a credential in its config or build history" >&2
    status=1
fi

[[ $status -eq 0 ]] && echo "ok: $IMAGE has no local files or credentials"
exit $status
