#!/usr/bin/env bash
# Deploy DocsRAG Lab to the production server: backup -> upload HEAD ->
# rebuild -> verify -> automatic rollback if verification fails.
#
# Usage: scripts/deploy.sh <command>
#   status          containers + public health check              (read-only)
#   logs [api|frontend]   last 100 log lines                      (read-only)
#   ps              processes in the api container, load, report times (read-only)
#   diff [@rev] [file]  what differs between a local revision (default HEAD)
#                   and the server (read-only); with a file path, print its
#                   unified diff (server -> revision)
#   deploy [@rev]   ship the committed HEAD; files deleted in git since the
#                   last deploy (or since @rev) are deleted on the server too;
#                   rolls back on failure
#   metrics [k]     run the retrieval ablation on the server, publish it,
#                   and copy frontend/metrics.json back for committing
#   rollback        restore the most recent backup and rebuild
#
# Config, from the environment or a git-ignored .deploy.env:
#   DEPLOY_HOST   ssh target, e.g. root@203.0.113.7               (required)
#   DEPLOY_PORT   ssh port, default 22
#   DEPLOY_PATH   project dir on the server; auto-detected from the running
#                 docker compose project when unset
#   PUBLIC_URL    default https://docsrag.am
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
case "${1:-}" in
  status | logs | ps | diff | deploy | metrics | rollback) ;;
  *) sed -n '2,22p' "$0"; exit 1 ;;
esac
if [[ -f .deploy.env ]]; then
  # shellcheck disable=SC1091
  source .deploy.env
fi
: "${DEPLOY_HOST:?set DEPLOY_HOST (environment or .deploy.env)}"
PUBLIC_URL="${PUBLIC_URL:-https://docsrag.am}"
BACKUPS='$HOME/docsrag-backups'   # expanded on the server, not here
SERVICES="api frontend"
DEPLOY_PORT="${DEPLOY_PORT:-22}"
[[ "$DEPLOY_PORT" =~ ^[0-9]+$ ]] || { echo "DEPLOY_PORT must be a number" >&2; exit 1; }
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15 -p "$DEPLOY_PORT" "$DEPLOY_HOST")

log() { printf '==> %s\n' "$*"; }

detect_path() {
  "${SSH[@]}" "docker ps --filter label=com.docker.compose.service=api \
    --format '{{.Label \"com.docker.compose.project.working_dir\"}}' | head -1"
}

if [[ -z "${DEPLOY_PATH:-}" ]]; then
  DEPLOY_PATH="$(detect_path || true)"
  [[ -n "$DEPLOY_PATH" ]] || { echo "Could not detect DEPLOY_PATH (is the api container running?)" >&2; exit 1; }
fi
[[ "$DEPLOY_PATH" != *"'"* ]] || { echo "DEPLOY_PATH must not contain quotes" >&2; exit 1; }

remote() { "${SSH[@]}" "cd '$DEPLOY_PATH' && $1"; }

# git archive applies core.autocrlf; force LF so shell scripts run on Linux.
archive_head() { git -c core.autocrlf=false archive --format=tar "${1:-HEAD}"; }

check_public() {
  curl -fsS --max-time 20 "$PUBLIC_URL/api/health" >/dev/null &&
    curl -fsS --max-time 20 -o /dev/null "$PUBLIC_URL/"
}

verify() {
  log "Checking nginx config"
  remote "docker compose exec -T frontend nginx -t" || return 1
  log "Waiting for $PUBLIC_URL/api/health"
  for _ in $(seq 1 30); do
    if check_public; then
      log "Healthy: $(curl -fsS --max-time 20 "$PUBLIC_URL/api/health")"
      return 0
    fi
    sleep 4
  done
  echo "Health check did not pass within 2 minutes" >&2
  return 1
}

run_local_tests() {
  local py=""
  [[ -x .venv/Scripts/python.exe ]] && py=.venv/Scripts/python.exe
  [[ -x .venv/bin/python ]] && py=.venv/bin/python
  if [[ -z "$py" ]]; then
    echo "No .venv: skipping local tests (python -m venv .venv && pip install -r requirements-dev.txt)" >&2
    return 0
  fi
  log "Running tests"
  "$py" -m pytest -q -p no:cacheprovider
}

backup() {
  local name
  name="$(date +%Y%m%d-%H%M%S).tgz"
  remote "mkdir -p $BACKUPS && tar czf $BACKUPS/$name --exclude=./data --exclude=./.venv --exclude=./.git . \
    && ls -1t $BACKUPS/*.tgz | tail -n +11 | xargs -r rm -f && echo $BACKUPS/$name"
}

restore() {
  local archive="$1"
  log "Restoring $archive"
  remote "tar xzf $archive -C . && docker compose up -d --build $SERVICES"
  verify || echo "WARNING: site still unhealthy after rollback; check: scripts/deploy.sh logs" >&2
}

cmd_status() {
  remote "docker compose ps"
  if check_public; then
    log "Public health: $(curl -fsS --max-time 20 "$PUBLIC_URL/api/health")"
  else
    log "Public health: FAILING"
    return 1
  fi
}

cmd_logs() {
  local service="${1:-api}"
  [[ " $SERVICES " == *" $service "* ]] || { echo "Service must be one of: $SERVICES" >&2; exit 1; }
  remote "docker compose logs --tail 100 $service"
}

cmd_ps() {
  remote "uptime; echo; docker compose top api; echo; ls -l --time-style=+%H:%M reports/ 2>/dev/null; date +'server time %H:%M'"
}

cmd_diff() {
  local tmp="/tmp/docsrag-head-$$" rev="HEAD" file=""
  if [[ "${1:-}" == @* ]]; then
    rev="${1#@}"
    shift
  fi
  file="${1:-}"
  git rev-parse --verify --quiet "$rev^{commit}" >/dev/null || { echo "Unknown revision: $rev" >&2; exit 1; }
  archive_head "$rev" | "${SSH[@]}" "rm -rf $tmp && mkdir -p $tmp && tar -xf - -C $tmp"
  if [[ -n "$file" ]]; then
    [[ "$file" != *"'"* && "$file" != *..* ]] || { echo "Bad path" >&2; exit 1; }
    remote "diff -u './$file' '$tmp/$file'; rm -rf $tmp" || true
    return
  fi
  log "Server vs local $rev ($(git rev-parse --short "$rev")) in $DEPLOY_PATH"
  remote "(cd $tmp && find . -type f | sort) | while read -r f; do
      if [ ! -f \"\$f\" ]; then echo \"only in HEAD    \$f\";
      elif ! cmp -s \"\$f\" \"$tmp/\$f\"; then echo \"differs         \$f\"; fi
    done
    find . -type f ! -path './data/*' ! -path './reports/*' ! -path './.git/*' \
        ! -path './.venv/*' ! -path '*/__pycache__/*' ! -path './.pytest_cache/*' \
        ! -name .env ! -name .deployed-rev | sort | while read -r f; do
      [ -f \"$tmp/\$f\" ] || echo \"only on server  \$f\"
    done
    rm -rf $tmp"
}

# Files deleted in git since the last deploy are deleted on the server too;
# uploading an archive alone only adds and overwrites.
prune_removed() {
  local prev="$1"
  if [[ -z "$prev" ]]; then
    log "No previous deploy revision known: not pruning removed files"
    return 0
  fi
  local removed
  removed="$(git diff --name-only --diff-filter=D "$prev" HEAD)"
  [[ -n "$removed" ]] || return 0
  log "Removing $(printf '%s\n' "$removed" | wc -l) file(s) deleted since $(git rev-parse --short "$prev")"
  printf '%s\n' "$removed" | "${SSH[@]}" "cd '$DEPLOY_PATH' && while IFS= read -r f; do
      case \"\$f\" in /*|*..*|'') continue ;; esac
      rm -f -- \"\$f\" && echo \"  removed \$f\"
      d=\$(dirname \"\$f\"); [ \"\$d\" = . ] || rmdir -p --ignore-fail-on-non-empty \"\$d\" 2>/dev/null || true
    done"
}

cmd_deploy() {
  if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    echo "Uncommitted changes: deploy ships the committed HEAD, so commit first." >&2
    exit 1
  fi
  # Revision currently on the server: from .deployed-rev, or `deploy @rev`
  # for servers deployed before that file existed.
  local prev="${1#@}"
  [[ -n "$prev" ]] || prev="$(remote "cat .deployed-rev 2>/dev/null || true")"
  if [[ -n "$prev" ]] && ! git rev-parse --verify --quiet "$prev^{commit}" >/dev/null; then
    echo "Previous revision $prev is not in this repository; not pruning" >&2
    prev=""
  fi
  run_local_tests
  log "Backing up $DEPLOY_HOST:$DEPLOY_PATH"
  local archive
  archive="$(backup | tail -1)"
  log "Backup: $archive"
  log "Uploading HEAD $(git rev-parse --short HEAD)"
  archive_head | "${SSH[@]}" "tar -xf - -C '$DEPLOY_PATH'"
  prune_removed "$prev"
  log "Rebuilding $SERVICES"
  if remote "docker compose up -d --build $SERVICES" && verify; then
    remote "echo $(git rev-parse HEAD) > .deployed-rev"
    log "Deployed $(git rev-parse --short HEAD) to $PUBLIC_URL"
  else
    echo "Deploy failed: rolling back" >&2
    restore "$archive"
    exit 1
  fi
}

cmd_metrics() {
  local top_k="${1:-5}"
  [[ "$top_k" =~ ^[0-9]+$ ]] || { echo "top_k must be a number" >&2; exit 1; }
  log "Running retrieval ablation on the server (~15 min on CPU: rerank is ~5 s/query)"
  # Separate sessions with stdin closed: one combined session stayed open
  # after the remote work had finished.
  remote "bash scripts/update_metrics.sh $top_k" </dev/null
  log "Publishing the new snapshot"
  remote "docker compose up -d --build frontend" </dev/null
  verify
  log "Copying the published snapshot back"
  curl -fsS --max-time 30 "$PUBLIC_URL/metrics.json" -o frontend/metrics.json
}

cmd_rollback() {
  local archive
  archive="$("${SSH[@]}" "ls -1t $BACKUPS/*.tgz 2>/dev/null | head -1")"
  [[ -n "$archive" ]] || { echo "No backups found" >&2; exit 1; }
  restore "$archive"
}

case "${1:-}" in
  status) cmd_status ;;
  logs) cmd_logs "${2:-api}" ;;
  ps) cmd_ps ;;
  diff) shift; cmd_diff "$@" ;;
  deploy) cmd_deploy "${2:-}" ;;
  metrics) cmd_metrics "${2:-5}" ;;
  rollback) cmd_rollback ;;
esac
