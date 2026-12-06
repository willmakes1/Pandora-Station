#!/bin/sh
# Fixed local RPC entry. No SSH, remote server or AI-selected shell command.
set -eu
exec 9>/run/pandora-workspace-mount.lock
flock 9
if ! mountpoint -q /srv/mini-harley-data; then
    mount -o loop,nodev,nosuid,noexec /var/lib/pandora-data.ext4 /srv/mini-harley-data
fi
flock -u 9
exec 9>&-
if [ "${1:-}" = '--install-check' ]; then
    /usr/sbin/runuser -u miniharley -- /usr/bin/python3 /opt/mini-harley/install_smoke.py
    exit $?
fi
exec /usr/sbin/runuser -u miniharley -- /usr/bin/python3 /opt/mini-harley/mini_harley_worker.py --config /opt/mini-harley/config.json
