#!/usr/bin/env bash
set -euo pipefail

# Thin on-demand rclone bridge for shipping Observatory plain-text packs to Google Drive.
# No schedule, no daemon, no lock/alert machinery. Never uploads SQLite databases.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DEFAULT_WORKBENCH="$REPO_ROOT/instances/papers/workbench/interp"
RCLONE_BIN="${OBSERVATORY_RCLONE_BIN:-/opt/homebrew/bin/rclone}"
REMOTE="${OBSERVATORY_DRIVE_REMOTE:-gdrive:observatory-pack}"

usage() {
  cat <<'EOF'
Usage: ./bin/drive-pack.sh <command> [args...]

On-demand plain-text pack bridge for Google Drive (default remote: gdrive:observatory-pack).
Refuses to push SQLite database or backup files (*.db, *.sqlite, *.sqlite3, *.bak).

Commands:
  push [file_or_dir...]   Push Markdown task packs to ${REMOTE}/in/.
                          With no arguments, scans instances/papers/workbench/interp/
                          for scan-*.md, inspect-*.md, and read-pack/.
  ls                      List contents under ${REMOTE}.
  pull [dest_dir]         Pull ${REMOTE}/out/ into dest_dir
                          (default: instances/papers/workbench/interp/from-drive/).
                          Never overwrites instances/papers/notes/.
  clean-in                Delete old task packs under ${REMOTE}/in/.
  -h, --help              Show this help message.

Environment overrides:
  OBSERVATORY_RCLONE_BIN    Path to rclone binary (default: /opt/homebrew/bin/rclone)
  OBSERVATORY_DRIVE_REMOTE  rclone remote base path (default: gdrive:observatory-pack)
EOF
}

require_rclone() {
  if [[ ! -x "$RCLONE_BIN" ]]; then
    echo "drive-pack: rclone not executable at $RCLONE_BIN" >&2
    exit 1
  fi
}

is_forbidden_name() {
  local name="$1"
  local lower
  lower="$(printf '%s' "$name" | tr '[:upper:]' '[:lower:]')"
  case "$lower" in
    *.db|*.sqlite|*.sqlite3|*.db-wal|*.db-shm|*.bak|*.bak.*)
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

guard_path() {
  local target="$1"
  if [[ -f "$target" ]]; then
    if is_forbidden_name "$(basename "$target")"; then
      echo "drive-pack: REFUSED forbidden database/backup file: $target" >&2
      exit 2
    fi
  elif [[ -d "$target" ]]; then
    local bad
    bad="$(find "$target" -type f \( \
      -iname '*.db' -o -iname '*.sqlite' -o -iname '*.sqlite3' -o \
      -iname '*.db-wal' -o -iname '*.db-shm' -o -iname '*.bak' -o -iname '*.bak.*' \
    \) -print -quit)"
    if [[ -n "$bad" ]]; then
      echo "drive-pack: REFUSED directory containing database/backup file: $bad" >&2
      exit 2
    fi
  else
    echo "drive-pack: path not found: $target" >&2
    exit 2
  fi
}

cmd_push() {
  require_rclone
  local targets=()
  if (( $# > 0 )); then
    targets=("$@")
  else
    shopt -s nullglob
    local scans=("$DEFAULT_WORKBENCH"/scan-*.md)
    local inspects=("$DEFAULT_WORKBENCH"/inspect-*.md)
    shopt -u nullglob
    targets+=("${scans[@]}" "${inspects[@]}")
    if [[ -d "$DEFAULT_WORKBENCH/read-pack" ]]; then
      local rp_files
      rp_files="$(find "$DEFAULT_WORKBENCH/read-pack" -type f -print -quit)"
      if [[ -n "$rp_files" ]]; then
        targets+=("$DEFAULT_WORKBENCH/read-pack")
      fi
    fi
    if (( ${#targets[@]} == 0 )); then
      echo "drive-pack: nothing to push in $DEFAULT_WORKBENCH (no scan-*.md, inspect-*.md, or non-empty read-pack/)."
      return 0
    fi
  fi

  local t
  for t in "${targets[@]}"; do
    guard_path "$t"
  done

  for t in "${targets[@]}"; do
    if [[ -d "$t" ]]; then
      local dname
      dname="$(basename "$t")"
      echo "[push dir] $t -> $REMOTE/in/$dname"
      "$RCLONE_BIN" copy "$t" "$REMOTE/in/$dname" --exclude '*.db' --exclude '*.sqlite*' --exclude '*.bak*' --exclude '.DS_Store'
    else
      echo "[push file] $t -> $REMOTE/in/$(basename "$t")"
      "$RCLONE_BIN" copyto "$t" "$REMOTE/in/$(basename "$t")"
    fi
  done
  echo "drive-pack: pushed ${#targets[@]} target(s) to $REMOTE/in/"
}

cmd_ls() {
  require_rclone
  "$RCLONE_BIN" ls "$REMOTE"
}

cmd_pull() {
  require_rclone
  local dest="${1:-$DEFAULT_WORKBENCH/from-drive}"
  local resolved_notes resolved_dest
  resolved_notes="$(cd "$REPO_ROOT/instances/papers" && pwd)/notes"
  mkdir -p "$dest"
  resolved_dest="$(cd "$dest" && pwd)"
  if [[ "$resolved_dest" == "$resolved_notes" || "$resolved_dest" == "$resolved_notes/"* ]]; then
    echo "drive-pack: REFUSED destination inside notes/ ($resolved_dest); pull to a staging directory instead." >&2
    exit 2
  fi
  echo "[pull] $REMOTE/out/ -> $resolved_dest"
  "$RCLONE_BIN" copy "$REMOTE/out/" "$resolved_dest" --exclude '.DS_Store'
}

cmd_clean_in() {
  require_rclone
  echo "[clean-in] deleting files under $REMOTE/in/"
  "$RCLONE_BIN" delete "$REMOTE/in/"
  "$RCLONE_BIN" rmdirs "$REMOTE/in/" --leave-root 2>/dev/null || true
}

main() {
  local cmd="${1:-}"
  case "$cmd" in
    -h|--help|"")
      usage
      if [[ -z "$cmd" ]]; then
        exit 1
      fi
      ;;
    push)
      shift
      cmd_push "$@"
      ;;
    ls)
      shift
      cmd_ls "$@"
      ;;
    pull)
      shift
      cmd_pull "$@"
      ;;
    clean-in)
      shift
      cmd_clean_in "$@"
      ;;
    *)
      echo "drive-pack: unknown command: $cmd" >&2
      usage >&2
      exit 1
      ;;
  esac
}

main "$@"
