#!/bin/bash
# Operator-only fresh distribution setup. Never run against a personal distro.
set -euo pipefail
umask 022
disk_gib=${1:?work disk GiB required}
instance=${2:?installer instance UUID required}
backend=${3:-wsl2}
project_components=${4:-}
[[ "$backend" = wsl2 || "$backend" = lima ]]
[[ "$disk_gib" =~ ^[0-9]+$ ]] && (( disk_gib >= 1 && disk_gib <= 372 ))
[[ "$instance" =~ ^[0-9a-fA-F-]{36}$ ]]
test "$(id -u)" = 0
arch=$(uname -m)
[[ "$arch" = x86_64 || ( "$backend" = lima && "$arch" = aarch64 ) ]]
source /etc/os-release
test "$ID" = ubuntu && test "$VERSION_ID" = 24.04
install -d -m 0755 /var/lib/pandora-install
# WSL can inherit the host packet directory; keep setup side effects in the guest.
cd /var/lib/pandora-install
marker=/var/lib/pandora-install/instance
if [ -e "$marker" ]; then
    test "$(cat "$marker")" = "$instance"
else
    # Refuse to adopt an unknown pre-existing runtime or data filesystem.
    test ! -e /opt/mini-harley/config.json
    test ! -e /var/lib/pandora-data.ext4
    printf '%s\n' "$instance" > "$marker"
fi
export DEBIAN_FRONTEND=noninteractive
apt-get update
blender_package=blender=4.0.2+dfsg-1ubuntu8
if [ "$backend" = lima ]; then blender_package=blender; fi
apt-get install -y --no-install-recommends \
    ca-certificates python3 python3-venv python3-numpy python3-pil python3-scipy python3-opencv \
    bubblewrap libseccomp2 apparmor apparmor-profiles e2fsprogs util-linux passwd \
    "$blender_package" libopenblas0-pthread \
    libopengl0 libwebkit2gtk-4.1-0 libsm6 fonts-dejavu-core xz-utils
# Use only distribution-supplied bubblewrap profiles when AppArmor is active;
# never globally disable user-namespace restrictions or AppArmor to pass setup.
if [ -d /sys/kernel/security/apparmor ]; then
    bwrap_profile_found=false
    for profile in /etc/apparmor.d/bwrap /etc/apparmor.d/bwrap-userns-restrict /etc/apparmor.d/usr.bin.bwrap; do
        if [ -f "$profile" ]; then
            apparmor_parser -r "$profile"
            bwrap_profile_found=true
        fi
    done
    if [ "$bwrap_profile_found" = false ]; then
        # Ubuntu 24.04 keeps this packaged policy in extra-profiles; installing
        # apparmor-profiles alone does not load it. Preserve its child-process
        # restrictions instead of writing an unconfined replacement policy.
        profile=/usr/share/apparmor/extra-profiles/bwrap-userns-restrict
        test -f "$profile" || { echo 'Missing distribution bubblewrap AppArmor policy.' >&2; exit 1; }
        install -o root -g root -m 0644 "$profile" /etc/apparmor.d/bwrap-userns-restrict
        apparmor_parser -r /etc/apparmor.d/bwrap-userns-restrict
    fi
fi
if ! id miniharley >/dev/null 2>&1; then
    worker_options=()
    if [ "$backend" = wsl2 ]; then
        # WSL distros share kernel process accounting by numeric user ID,
        # even when /proc cannot see the other distro's threads. Give a new
        # workspace a stable independent ID. Never renumber an existing owner.
        worker_uid=$(python3 -c 'import sys, uuid; print(1000000 + uuid.UUID(sys.argv[1]).int % 15000000)' "$instance")
        worker_options=(--uid "$worker_uid" --no-log-init -K SYS_UID_MAX=15999999)
    fi
    useradd --system "${worker_options[@]}" --create-home --home-dir /home/miniharley --shell /usr/sbin/nologin miniharley
fi
# Fail before the larger runtime installs if this kernel/policy cannot create
# the same unprivileged private namespaces used for agent execution. Never
# retry with shared networking, root execution or relaxed global restrictions.
if ! /usr/bin/timeout 30 /usr/sbin/runuser -u miniharley -- /usr/bin/bwrap \
    --unshare-all --die-with-parent --new-session --cap-drop ALL \
    --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
    --proc /proc --dev /dev --chdir / -- /usr/bin/true; then
    echo 'The unprivileged workspace namespace check failed; sandbox protections were not relaxed.' >&2
    exit 1
fi
echo 'Unprivileged workspace namespace check passed.'
# No sudo group, password login, SSH service, listening inference process or
# copied identity data. Only the fixed root entry can mount the work disk.
install -d -m 0755 /opt/mini-harley /srv/mini-harley-data
install -d -m 0700 -o miniharley -g miniharley /var/lib/mini-harley
install -d -m 0750 -o miniharley -g miniharley /var/lib/pandora-install/checks
source_root=/var/lib/pandora-install/source
/bin/bash "$source_root/pandora/install_document_runtime.sh"
# Coding/game runtimes are an explicit optional bundle. Plain workspace setup
# carries the helper but avoids downloading an editor or engine unnecessarily.
if [ -n "$project_components" ]; then
    /usr/bin/python3 -I "$source_root/pandora/install_project_runtime.py" \
        --components "$project_components" --instance "$instance"
fi
find "$source_root/pandora" -maxdepth 1 -type f \( -name '*.py' -o -name '*.md' \) \
    -exec install -o root -g root -m 0444 '{}' /opt/mini-harley/ \;
install -o root -g root -m 0555 "$source_root/workspace/local_workspace_entry.sh" /opt/mini-harley/local_workspace_entry.sh
install -o root -g root -m 0444 "$source_root/workspace/install_smoke.py" /opt/mini-harley/install_smoke.py
image=/var/lib/pandora-data.ext4
bytes=$((disk_gib * 1024 * 1024 * 1024))
if [ ! -e "$image" ]; then
    # Sparse allocation is a logical ceiling; it is not free physical storage.
    truncate -s "$bytes" "$image"
    chmod 0600 "$image"
    mkfs.ext4 -q -m 0 -L pandora-data "$image"
fi
test "$(stat -c %s "$image")" = "$bytes"
mountpoint -q /srv/mini-harley-data || mount -o loop,nodev,nosuid,noexec "$image" /srv/mini-harley-data
test "$(findmnt -n -o LABEL --target /srv/mini-harley-data)" = pandora-data
install -d -m 0700 -o miniharley -g miniharley /srv/mini-harley-data/sessions
if [ ! -f /opt/mini-harley/config.json ]; then
python3 - <<'PY'
import json,secrets
from pathlib import Path
config = {
    'node_id': 'mini-harley', 'peer_id': 'harley-pc',
    'node_tokens': {'harley-pc': secrets.token_urlsafe(48)},
    'state_dir': '/var/lib/mini-harley', 'data_mount': '/srv/mini-harley-data',
    'planning_only': False, 'bounded_work_enabled': True,
    'owner_review_required': False, 'collaboration_enabled': False,
    'model_id': 'local-workspace-no-inference', 'model_endpoint': 'http://127.0.0.1:1',
}
Path('/opt/mini-harley/config.json').write_text(json.dumps(config,indent=2)+'\n')
PY
else
# Repair only the obsolete self-token from this installer-owned workspace.
# Mailbox tokens identify counterpart callers, never the local worker itself.
# Keep the peer token and every operator/runtime setting unchanged.
python3 - <<'PY'
import json, os, tempfile
from pathlib import Path
path = Path('/opt/mini-harley/config.json')
config = json.loads(path.read_text())
tokens = config.get('node_tokens', {})
local = config.get('node_id')
if isinstance(tokens, dict) and local in tokens:
    del tokens[local]
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='config-repair-', delete=False) as stream:
        json.dump(config, stream, indent=2)
        stream.write('\n')
    os.replace(stream.name, path)
PY
fi
chown root:miniharley /opt/mini-harley/config.json
chmod 0440 /opt/mini-harley/config.json
if [ ! -x /opt/mini-harley-cad/bin/python ]; then
    python3 -m venv /opt/mini-harley-cad
fi
touch /opt/mini-harley-cad/.install-incomplete
if /opt/mini-harley-cad/bin/python -m pip install --only-binary=:all: \
    --report /var/lib/pandora-install/cad-install.json cadquery==2.8.0 \
    && /opt/mini-harley-cad/bin/python -m pip check \
    && /opt/mini-harley-cad/bin/python -c 'import cadquery; assert cadquery.Workplane("XY").box(1,1,1).val().isValid()'; then
    rm /opt/mini-harley-cad/.install-incomplete
elif [ "$backend" != lima ]; then
    exit 1
else
    printf '%s\n' 'CadQuery native wheels unavailable; Python, Blender and document tools remain enabled.'
fi
install -d -m 0755 /opt/pandora-slicer
touch /opt/pandora-slicer/.install-incomplete
if python3 "$source_root/workspace/install_slicer.py" --payloads "$source_root/payloads"; then
    rm /opt/pandora-slicer/.install-incomplete
elif [ "$backend" != lima ]; then
    exit 1
else
    printf '%s\n' 'OrcaSlicer setup failed; slicing stays disabled. Repair setup to retry the verified native runtime.'
fi
if [ "$backend" = lima ]; then
    printf '%s\n' '{"backend":"lima","required":["execution_available","blender_available","cad_available","slicer_available","documents_available"],"host_mounts":false}' \
        > /var/lib/pandora-install/capabilities.json
fi
if [ -f "$source_root/assets/harley.glb" ]; then
    # This uses only public packet data and the installed Blender version.
    # Never transfer the owner's original .blend or profile into the VM.
    /usr/bin/blender --background --factory-startup --disable-autoexec -t 2 \
        --python-exit-code 70 --python "$source_root/workspace/create_avatar_source.py"
fi
dpkg-query -W -f='${Package}\t${Version}\n' > /var/lib/pandora-install/packages.tsv
# WSL kernel/VM is shared by the platform; agent code additionally runs in
# unprivileged namespaces without network, host disks or configuration access.
if [ "$backend" = wsl2 ]; then
cat > /etc/wsl.conf <<'EOF'
[automount]
enabled=false
mountFsTab=false
[interop]
enabled=false
appendWindowsPath=false
[user]
default=miniharley
EOF
fi
printf '%s\n' 'Provisioning complete. Restart this distro only, then run the fixed installation smoke check.'
