#!/bin/bash
set -eu
# Use the calling user and only add Docker for this process.
if ! docker info >/dev/null 2>&1; then
    exec sudo -n setpriv --reuid="$(id -u)" --regid="$(id -g)" --groups="$(getent group docker|cut -d: -f3)" env HOME="$HOME" USER="$USER" PATH="$PATH" "$(dirname "$0")/host.sh" "$@"
fi
exec "$(dirname "$0")/host.sh" "$@"
