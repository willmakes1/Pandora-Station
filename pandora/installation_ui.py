"""Review local hardware and explicit model acquisition before installation.

This is an application setup screen, not a VM provisioner or installer. Merely
opening it cannot alter configuration, contact model hubs, or launch a model.
"""
from __future__ import annotations

import threading
import shlex
from pathlib import Path

from PyQt6.QtCore import QObject, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox,
    QPushButton, QScrollArea, QSpinBox, QVBoxLayout, QWidget,
)

from .portable_setup import (
    DEFAULT_VM_DISK_GIB, DEFAULT_WORKSPACE_QUOTA_BYTES, GIB,
    build_setup_plan, detect_hardware, model_download_approval,
)


class _Scan(QObject):
    finished = pyqtSignal(dict, dict)
    failed = pyqtSignal(str)


class InstallationSetupDialog(QDialog):
    def __init__(self, settings, parent=None, *, first_run=False, snapshot=None):
        super().__init__(parent)
        self.setWindowTitle('Pandora Station setup')
        self.resize(780, 660)
        self.settings_patch, self.download_ids = {}, []
        self.download_approval = {}
        self.plan, self.readiness, self.model_checks = None, {}, {}
        self._settings = dict(settings)
        self._scan = _Scan(self)
        self._scan.finished.connect(self._show_plan)
        self._scan.failed.connect(self._scan_failed)
        layout = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        self.content = QVBoxLayout(content)
        self.summary = QLabel('Checking local hardware and cached files…')
        self.summary.setWordWrap(True)
        self.content.addWidget(self.summary)
        self.first_steps = QLabel('Review hardware and choose model files. After saving, select the installed reasoner in Agent Config, then Activate from its main workspace.')
        self.first_steps.setObjectName('muted')
        self.first_steps.setWordWrap(True)
        self.first_steps.setVisible(first_run)
        self.content.addWidget(self.first_steps)
        self.hardware_profile = QComboBox()
        for title, value in (('Auto · detected hardware', 'auto'), ('CPU only', 'cpu'), ('Low memory', 'compact')):
            self.hardware_profile.addItem(title, value)
        self.hardware_profile.setToolTip('Recalculate a proposal only. CPU only requests CPU inference; Low memory recommends a compact model and short context. Apply recommended settings must be checked to save these changes.')
        self.hardware_profile.currentIndexChanged.connect(self._profile_changed)
        self.content.addWidget(self.hardware_profile)
        self.external_model = QLabel()
        self.external_model.setWordWrap(True)
        self.external_model.setOpenExternalLinks(True)
        self.content.addWidget(self.external_model)
        self.external_command = QLineEdit()
        self.external_command.setReadOnly(True)
        self.external_command.setToolTip('Copy this command only after reviewing and approving the download size on the linked model page. Pandora does not run it automatically.')
        self.content.addWidget(self.external_command)
        self.models_box = QVBoxLayout()
        self.content.addLayout(self.models_box)
        self.total = QLabel()
        self.total.setWordWrap(True)
        self.total.setToolTip('Only selected files missing from the local cache count toward this download. Matching vision files are included; software and derived runtime caches are additional.')
        self.content.addWidget(self.total)
        self.apply_profile = QCheckBox('Apply recommended model and hardware settings')
        self.apply_profile.setChecked(first_run)
        self.apply_profile.setToolTip(
            'Explicitly replace model/GPU choices and CPU/memory allocations with the detected profile. '
            'Uses a hardware-sized starting context; disables speech, automatic activity and specialist switching. '
            'Existing identity, prompts and memories are preserved. Restart to apply memory allocation changes.')
        self.content.addWidget(self.apply_profile)
        form = QFormLayout()
        self.vm_disk = QSpinBox()
        self.vm_disk.setRange(1, DEFAULT_WORKSPACE_QUOTA_BYTES // GIB)
        self.vm_disk.setSuffix(' GiB')
        prefs = settings.get('installation_setup', {})
        if not isinstance(prefs, dict):
            prefs = {}
        requested = prefs.get('vm_disk_gib', DEFAULT_VM_DISK_GIB)
        self.vm_disk.setValue(requested if type(requested) is int else DEFAULT_VM_DISK_GIB)
        self.vm_disk.setToolTip(
            'Capacity requested for the private VM work/artifact disk at installation. '
            '32 GiB is recommended for a fresh installation. Saved sizes are retained; this preference does not resize an existing VM. '
            'The 400 GB Pandora Station allowance and host VM operating-system space are separate.')
        form.addRow('Sandbox disk size', self.vm_disk)
        self.content.addLayout(form)
        notice = QLabel('For new sandboxes only; existing disks stay unchanged. The 400 GB app allowance is separate.')
        notice.setWordWrap(True)
        self.content.addWidget(notice)
        self.download_check = QCheckBox('Download selected missing models after saving')
        self.download_check.setToolTip('Shows exact listed model bytes for approval first. '
                                       'Cached models are reused. Inference stays offline.')
        self.content.addWidget(self.download_check)
        self.prepare_cached = QCheckBox('Prepare cached Qwen4 for Strata · additional 23.891 GB')
        self.prepare_cached.setEnabled(False)
        self.prepare_cached.setToolTip('Available once both Qwen4 model and vision files are cached. A separate approval confirms local conversion and disk space; no model download is implied.')
        self.content.addWidget(self.prepare_cached)
        self.components = QLabel()
        self.components.setWordWrap(True)
        self.details_button = QPushButton('Technical details')
        self.details_button.setCheckable(True)
        self.details_button.setToolTip('Show runtime availability, disk accounting and hardware recommendations. This changes only the view.')
        self.details_button.toggled.connect(self.components.setVisible)
        self.content.addWidget(self.details_button)
        self.components.hide()
        self.content.addWidget(self.components)
        self.mac_software = QWidget()
        mac_layout = QVBoxLayout(self.mac_software)
        mac_layout.setContentsMargins(0, 4, 0, 4)
        hint = QLabel('Optional Mac tools · copy a setup command and paste it into Terminal. Setup asks before installing software; model files are separate.')
        hint.setWordWrap(True); hint.setObjectName('muted'); mac_layout.addWidget(hint)
        self.mac_setup_copy_buttons = {}
        for title, action in (('Image generation', 'images'), ('Speech and microphone', 'speech')):
            line = QHBoxLayout()
            label = QLabel(title); line.addWidget(label)
            command = QLineEdit('bash Pandora.command ' + action)
            command.setReadOnly(True); command.setAccessibleName(title + ' setup command')
            line.addWidget(command, 1)
            copy = QPushButton('Copy')
            copy.setToolTip('Copy the command with the installation folder included. This does not execute it or approve downloads.')
            copy.clicked.connect(lambda _checked=False, action=action: self._copy_mac_setup(action))
            self.mac_setup_copy_buttons[action] = copy
            line.addWidget(copy); mac_layout.addLayout(line)
        self.mac_setup_notice = QLabel('')
        self.mac_setup_notice.setWordWrap(True); mac_layout.addWidget(self.mac_setup_notice)
        self.mac_software.hide()
        self.content.addWidget(self.mac_software)
        self.content.addStretch()
        scroll.setWidget(content)
        layout.addWidget(scroll)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        self.save_button = QPushButton('Save setup')
        self.save_button.setEnabled(False)
        buttons.addButton(self.save_button, QDialogButtonBox.ButtonRole.AcceptRole)
        self.save_button.clicked.connect(self._save)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        if snapshot is not None:
            self._show_plan(*snapshot)
        else:
            # Avoid a blocking nvidia-smi/cache probe on the GUI thread.
            signal = self._scan
            def scan():
                try:
                    from .portable_setup import installation_readiness
                    plan = build_setup_plan(detect_hardware(), hardware_profile=prefs.get('hardware_profile', 'auto'))
                    readiness = installation_readiness(plan)
                    signal.finished.emit(plan, readiness)
                except Exception as exc:
                    try:
                        signal.failed.emit(str(exc))
                    except RuntimeError:  # Dialog closed while inventory ran.
                        pass
            threading.Thread(target=scan, daemon=True, name='pandora-setup-inventory').start()

    def _scan_failed(self, message):
        self.summary.setText('Setup inventory unavailable: ' + message)

    def _profile_changed(self, *_):
        if self.plan is None:
            return
        from .portable_setup import installation_readiness
        plan = build_setup_plan(self.plan['hardware'], vm_disk_gib=self.vm_disk.value(),
                                hardware_profile=self.hardware_profile.currentData())
        self._show_plan(plan, installation_readiness(plan))

    def _show_plan(self, plan, readiness):
        self.plan, self.readiness = plan, readiness
        self.hardware_profile.blockSignals(True)
        self.hardware_profile.setCurrentIndex(max(0, self.hardware_profile.findData(plan.get('hardware_profile', 'auto'))))
        self.hardware_profile.blockSignals(False)
        while self.models_box.count():
            item = self.models_box.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.model_checks.clear()
        hardware = plan['hardware']
        ram = hardware.get('ram_bytes')
        ram_label = f'{ram / GIB:.1f} GiB RAM' if ram else 'RAM unknown'
        mac = hardware.get('platform') == 'Darwin'
        self.mac_software.setVisible(mac)
        gpus = ', '.join(f"{g.get('name', 'GPU')} ({g['total_mib'] / 1024:.1f} GiB)"
                         for g in hardware.get('gpus', []) if g.get('total_mib')) or 'No NVIDIA GPU'
        if mac:
            gpus = 'Apple Silicon · shared memory / Metal' if hardware.get('architecture', hardware.get('machine')) in {'arm64', 'aarch64'} else 'Intel Mac · CPU profile'
        platform_label = ('macOS' if mac else hardware.get('platform', 'Windows')) + (' / WSL' if hardware.get('wsl') else '')
        self.summary.setText(f"{platform_label} · {ram_label} · {hardware.get('cpu_logical_threads', '?')} CPU threads\n{gpus}\n"
                             f"Recommended: {plan['recommended_reasoner']} · {plan['settings']['agent_context']:,} context")
        external = plan.get('external_model')
        self.external_model.setVisible(bool(external))
        self.external_command.setVisible(bool(external))
        if external:
            self.external_model.setText(f"{external['device_policy']} · <a href=\"{external['review_url']}\">Review model size</a>. Install local Ollama, then approve/download the model yourself.")
            self.external_command.setText(external['command'])
        states = {row['id']: row for row in readiness.get('models', [])}
        self.prepare_cached.setEnabled(hardware.get('platform', 'Windows') == 'Windows' and not external and
            all(states.get(key, {}).get('cached') for key in ('qwen4-35b-a3b-q4', 'qwen4-projector-f16')))
        if not self.prepare_cached.isEnabled():
            self.prepare_cached.setChecked(False)
        self.prepare_cached.setVisible(not mac)
        for row in plan['models']:
            cached = bool(states.get(row['id'], {}).get('cached'))
            size = f"{row['bytes'] / 1e9:.3f} GB" if row['bytes'] else 'size unknown'
            label = row['name'] + ' · ' + ('cached' if cached else size)
            if not row['bytes_complete']:
                label += ' · supporting files not yet sized'
            check = QCheckBox(label)
            # Do not offer approval of an incomplete download estimate.
            check.setChecked(bool(row['selected'] and (cached or row['bytes_complete'])))
            native_mac_model = row['id'] in {                'qwen35-9b-q4', 'qwen35-9b-projector-f16',                'qwen4-35b-a3b-q4', 'qwen4-projector-f16'}            if (row['id'] in {'dreamshaper-8', 'sdxl-turbo'} and
                    any(c.get('id') == 'image_native' and c.get('status') == 'present'
                        for c in readiness.get('components', []))):
                native_mac_model = True
            supported_cache = hardware.get('platform', 'Windows') == 'Windows' or (mac and native_mac_model)            check.setEnabled(supported_cache and (cached or row['bytes_complete']))
            check.setToolTip(f"{row['repo']}\n{row['bytes'] or 'Unknown'} bytes · {row['byte_scope']}\n"
                             'Select files to cache here; choose the active reasoner on the AI Agent tab. '
                             'Software, conversion caches and temporary space are additional. '
                             'Mesh downloads need a complete supporting-file size review first.')
            if mac and not native_mac_model:
                check.setToolTip('This model is not offered by the native Mac setup path. Use the supported reasoner options; optional image and speech software has its own setup.\n' + check.toolTip())
            check.toggled.connect(self._update_total)
            self.model_checks[row['id']] = check
            self.models_box.addWidget(check)
        lines = [f"{r['name']}: {r['status']} — {r.get('detail', '')}"
                 for r in readiness.get('components', [])]
        lines.extend(plan['warnings'])
        self.components.setText('\n'.join(lines))
        self.save_button.setEnabled(True)
        self._update_total()

    def _copy_mac_setup(self, action):
        if action not in {'images', 'speech'}:
            return
        root = Path(__file__).resolve().parents[1]
        QApplication.clipboard().setText('cd ' + shlex.quote(str(root)) + ' && bash Pandora.command ' + action)
        self.mac_setup_notice.setText('Command copied. Paste it into Terminal, then review the installation prompt.')

    def selected_downloads(self):
        selected = set(self.selected_model_ids())
        cached = {row['id'] for row in self.readiness.get('models', []) if row.get('cached')}
        return [row for row in self.plan['models'] if row['id'] in selected - cached]

    def _update_total(self, *_):
        rows = self.selected_downloads()
        total = sum(row['bytes'] or 0 for row in rows)
        self.total.setText(f'Selected downloads: {total / 1e9:.3f} GB ({total:,} bytes).')

    def _save(self):
        rows = self.selected_downloads() if self.download_check.isChecked() else []
        if rows:
            if any(not row['bytes_complete'] for row in rows):
                QMessageBox.information(self, 'Download size', 'Complete file sizes must be reviewed before acquisition.')
                return
            total = sum(row['bytes'] for row in rows)
            free = self.plan['hardware'].get('disk_free_bytes')
            if free is not None and free < total:
                QMessageBox.warning(self, 'Disk space', 'Not enough free space for the selected model files.')
                return
            detail = '\n'.join(f"{row['name']}: {row['bytes']:,} bytes" for row in rows)
            answer = QMessageBox.question(self, 'Approve local model cache',
                detail + f'\n\nTotal: {total:,} bytes ({total / 1e9:.3f} GB).\n'
                'Runtime software, derived caches and temporary space are additional. Download these files?',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                return
        patch = dict(self.plan['settings']) if self.apply_profile.isChecked() else {}
        patch['installation_setup'] = {
            'version': 1, 'reviewed': True, 'vm_disk_gib': self.vm_disk.value(),
            'workspace_quota_bytes': DEFAULT_WORKSPACE_QUOTA_BYTES,
            'selected_models': self.selected_model_ids(),
            'hardware_profile': self.hardware_profile.currentData(),
        }
        self.settings_patch = patch
        self.download_ids = [row['id'] for row in rows]
        self.download_approval = model_download_approval(rows)
        if self.prepare_cached.isChecked():
            self.download_ids = list(dict.fromkeys(self.download_ids + ['qwen4-35b-a3b-q4', 'qwen4-projector-f16']))
        self.accept()

    def selected_model_ids(self):
        """Persist the same dependency-complete selection that was reviewed."""
        selected = {key for key, field in self.model_checks.items() if field.isChecked()}
        for model, projector in (('qwen35-9b-q4', 'qwen35-9b-projector-f16'),
                                 ('qwen4-35b-a3b-q4', 'qwen4-projector-f16')):
            if model in selected:
                selected.add(projector)
        return [row['id'] for row in self.plan['models'] if row['id'] in selected]
