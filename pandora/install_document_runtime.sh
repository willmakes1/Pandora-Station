#!/bin/bash
# Operator provisioning only. Never exposed as an agent shell command.
# Adds an isolated document runtime; no VM restart or model/app reconfiguration.
set -euo pipefail
test "$(id -u)" = 0
umask 022
export DEBIAN_FRONTEND=noninteractive
apt-get install -y --no-install-recommends --no-upgrade \
    python3-venv python3-uno libreoffice-writer libreoffice-calc libreoffice-impress fonts-dejavu-core
runtime=/opt/pandora-documents
if [ ! -x "$runtime/bin/python" ]; then
    python3 -m venv --system-site-packages "$runtime"
fi
# Wheels cached by pip; inference/model packages are intentionally absent.
"$runtime/bin/python" -m pip install --only-binary=:all: \
    reportlab==4.5.0 openpyxl==3.1.5 python-docx==1.2.0 python-pptx==1.0.2 PyMuPDF==1.27.2.3
"$runtime/bin/python" - <<'PY'
import importlib, importlib.metadata, json, pathlib, subprocess
for name in ('reportlab', 'openpyxl', 'docx', 'pptx', 'fitz', 'uno'):
    importlib.import_module(name)
result = {'schema': 1, 'packages': {name: importlib.metadata.version(name) for name in
    ('reportlab', 'openpyxl', 'python-docx', 'python-pptx', 'PyMuPDF')},
    'office': subprocess.check_output(['/usr/bin/libreoffice', '--version'], text=True).strip(),
    'scope': 'Dependencies imported; document generation/conversion requires separate execution evidence.'}
pathlib.Path('/opt/pandora-documents/ready.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result))
PY
chmod -R a+rX,go-w "$runtime"
echo 'DOCUMENT RUNTIME INSTALLED. Existing trials and models were not restarted.'
