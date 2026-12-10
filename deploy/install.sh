#!/bin/bash
# Render tollfree's systemd units into /etc/systemd/system and reload systemd.
# The units are system units that run as the user who owns the CLI logins (User=, Group=), because
# only the system manager can apply their file-access limits.
# Every path is found on this host now, as that user (command -v, readlink -f, npm prefix -g, the
# tollfree config); none is built in. Nothing is enabled or started unless --enable is given.
#
# Usage: sudo deploy/install.sh [--user NAME] [--config PATH] [--enable]
#   --user NAME    the user tollfree runs as (default: the user who ran sudo); never root
#   --config PATH  tollfree config file (default: ~NAME/.config/tollfree/config.yaml)
#   --enable       also run: systemctl enable --now tollfree.service tollfree-smoke.timer
set -euo pipefail

die() { echo "install.sh: $*" >&2; exit 1; }

deploy_dir=$(cd "$(dirname "$0")" && pwd -P)
repo=$(dirname "$deploy_dir")

user="${SUDO_USER:-}"
config=""
enable=no
discover=no
while [ $# -gt 0 ]; do
  case "$1" in
    --user) [ $# -ge 2 ] || die "--user needs a name"; user="$2"; shift 2 ;;
    --config) [ $# -ge 2 ] || die "--config needs a path"; config="$2"; shift 2 ;;
    --enable) enable=yes; shift ;;
    --discover) discover=yes; shift ;;  # internal: runs as the target user, prints KEY=VALUE lines
    *) die "unknown argument: $1" ;;
  esac
done

discover() {
  local home python paths state_dir api_key_dir bind_ro bind_rw smoke_ro unit_path search_path
  local claude codex node agy d found missing
  home=$(cd "$HOME" && pwd -P)
  python="$repo/.venv/bin/python"
  [ -n "$config" ] || config="$home/.config/tollfree/config.yaml"
  [ -x "$python" ] || die "no venv python at $python; create the venv first"
  [ -f "$config" ] || die "config file not found: $config"
  config=$(readlink -f "$config")

  # state_dir and api_key_file come from tollfree's own config loader, so its defaults apply.
  paths=$("$python" -c 'import sys; from tollfree.config import load_config; c = load_config(sys.argv[1]); print(c.state_dir); print(c.api_key_file)' "$config") \
    || die "tollfree could not load $config"
  state_dir=$(printf '%s\n' "$paths" | sed -n 1p)
  api_key_dir=$(dirname "$(printf '%s\n' "$paths" | sed -n 2p)")
  [ -d "$state_dir" ] || die "state_dir $state_dir does not exist; sign the CLIs in first"

  bind_ro=""
  bind_rw=""
  smoke_ro=""
  unit_path=""

  # add LIST DIR: append DIR to the named list if it is under HOME (ProtectHome hides only HOME)
  # and not already covered by an entry in that list.
  add() {
    local dir entry current
    dir=$(readlink -f "$2")
    case "$dir" in *[[:space:]]*) die "path with whitespace cannot be bound: $dir" ;; esac
    [ "$dir" != "$home" ] || die "refusing to bind all of HOME ($2); that would undo ProtectHome"
    case "$dir/" in "$home"/*) ;; *) return 0 ;; esac
    eval "current=\$$1"
    for entry in $current; do
      case "$dir/" in "$entry"/*) return 0 ;; esac
    done
    eval "$1=\"\$current \$dir\""
  }

  add_path() {
    case ":$unit_path:" in *":$1:"*) ;; *) unit_path="${unit_path:+$unit_path:}$1" ;; esac
  }

  # Search PATH plus the usual per-user install folders, which a non-login shell may lack.
  search_path="$PATH:$home/.local/bin"
  if command -v npm >/dev/null 2>&1; then
    search_path="$search_path:$(npm prefix -g 2>/dev/null)/bin"
  fi
  find_cli() { PATH="$search_path" command -v "$1" 2>/dev/null || true; }

  # A CLI needs its command folder (for PATH) and its real install folder: LEVELS directories up
  # from the file the command resolves to.
  add_cli() {
    local cmd root i
    cmd=$1
    root=$(readlink -f "$cmd")
    for i in $(seq "$2"); do root=$(dirname "$root"); done
    add bind_ro "$root"
    add bind_ro "$(dirname "$cmd")"
    add_path "$(dirname "$cmd")"
  }

  # Shared by both units: the repo, the config and key folders, and the interpreter the venv
  # resolves to if that lives under HOME (uv, pyenv).
  for d in "$repo" "$(dirname "$config")" "$api_key_dir" "$(dirname "$(dirname "$(readlink -f "$python")")")"; do
    add bind_ro "$d"
    add smoke_ro "$d"
  done
  add bind_rw "$state_dir"

  found=""
  missing=""

  claude=$(find_cli claude)
  if [ -n "$claude" ]; then add_cli "$claude" 1; found="$found claude=$claude"; else missing="$missing claude"; fi

  codex=$(find_cli codex)
  if [ -n "$codex" ]; then
    # codex is a node script in an npm package (bin/codex.js): bind the package folder and node.
    add_cli "$codex" 2
    node=$(find_cli node)
    [ -n "$node" ] || die "codex found at $codex but node is not on PATH"
    add_cli "$node" 2
    found="$found codex=$codex node=$node"
  else
    missing="$missing codex"
  fi

  agy=$(find_cli agy)
  if [ -n "$agy" ]; then
    add_cli "$agy" 1
    found="$found agy=$agy"
    # agy keeps its login and conversations here and writes to both.
    for d in "$home/.gemini/antigravity-cli" "$home/.config/antigravity"; do
      if [ -d "$d" ]; then add bind_rw "$d"; else echo "warning: agy folder $d not found; agy is probably not signed in" >&2; fi
    done
  else
    missing="$missing agy"
  fi

  add_path /usr/local/bin
  add_path /usr/bin
  add_path /bin

  printf 'HOME=%s\nPYTHON=%s\nCONFIG=%s\nPATH=%s\nBIND_RO=%s\nBIND_RW=%s\nSMOKE_RO=%s\nFOUND=%s\nMISSING=%s\n' \
    "$home" "$python" "$config" "$unit_path" "${bind_ro# }" "${bind_rw# }" "${smoke_ro# }" "${found# }" "${missing# }"
}

if [ "$discover" = yes ]; then
  discover
  exit 0
fi

[ -n "$user" ] || die "run with sudo, or name the user with --user"
uid=$(id -u "$user" 2>/dev/null) || die "no such user: $user"
[ "$uid" != 0 ] || die "refusing to run tollfree as root; name the user who owns the CLI logins"
group=$(id -gn "$user")
unit_dir="${TOLLFREE_UNIT_DIR:-/etc/systemd/system}"
[ -z "$config" ] || config=$(readlink -f "$config")

# Discovery runs as the target user, so it sees that user's PATH, HOME, npm prefix and files.
if [ "$(id -un)" = "$user" ]; then
  facts=$(bash "$deploy_dir/install.sh" --discover ${config:+--config "$config"})
else
  facts=$(sudo -H -u "$user" bash "$deploy_dir/install.sh" --discover ${config:+--config "$config"})
fi

while IFS='=' read -r key value; do
  case "$key" in
    HOME) home=$value ;;
    PYTHON) python=$value ;;
    CONFIG) config=$value ;;
    PATH) unit_path=$value ;;
    BIND_RO) bind_ro=$value ;;
    BIND_RW) bind_rw=$value ;;
    SMOKE_RO) smoke_ro=$value ;;
    FOUND) found=$value ;;
    MISSING) missing=$value ;;
  esac
done <<EOF
$facts
EOF

render() {
  local text
  text=$(cat "$1")
  text=${text//@USER@/"$user"}
  text=${text//@GROUP@/"$group"}
  text=${text//@HOME@/"$home"}
  text=${text//@PYTHON@/"$python"}
  text=${text//@CONFIG@/"$config"}
  text=${text//@PATH@/"$unit_path"}
  text=${text//@BIND_RO@/"$bind_ro"}
  text=${text//@BIND_RW@/"$bind_rw"}
  text=${text//@SMOKE_RO@/"$smoke_ro"}
  printf '%s\n' "$text" > "$2"
}

mkdir -p "$unit_dir"
render "$deploy_dir/tollfree.service.in" "$unit_dir/tollfree.service"
render "$deploy_dir/tollfree-smoke.service.in" "$unit_dir/tollfree-smoke.service"
cp "$deploy_dir/tollfree-smoke.timer" "$unit_dir/tollfree-smoke.timer"

echo "User=$user Group=$group"
echo "Found: ${found:-none}"
[ -z "$missing" ] || echo "Not found (tollfree reports these as provider_missing): $missing"
echo "Wrote:"
echo "  $unit_dir/tollfree.service"
echo "  $unit_dir/tollfree-smoke.service"
echo "  $unit_dir/tollfree-smoke.timer"
echo "PATH=$unit_path"
echo "BindReadOnlyPaths=$bind_ro"
echo "BindPaths=$bind_rw"
echo "Smoke BindReadOnlyPaths=$smoke_ro"

systemctl daemon-reload
if [ "$enable" = yes ]; then
  systemctl enable --now tollfree.service tollfree-smoke.timer
  echo "Enabled and started tollfree.service and tollfree-smoke.timer."
else
  echo "Nothing enabled or started. To do that: sudo deploy/install.sh --enable"
fi
