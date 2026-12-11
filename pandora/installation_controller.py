"""Explicit, offline-first setup review shared by fresh and existing installs."""
from PyQt6.QtWidgets import QDialog, QMessageBox


class InstallationControllerMixin:
    def open_installation_setup(self, *, first_run=False):
        from .installation_ui import InstallationSetupDialog
        idle = getattr(self, 'idle', None)
        busy = bool(self.recording or (self.job and self.job.is_alive())
                    or self._activation or getattr(self, '_visual_trial_token', None)
                    or (idle and (idle.busy() or idle.working())))
        if busy:
            QMessageBox.information(self.window, 'Setup',
                'Pause current work before reviewing installation settings.')
            return
        # Inhibit new idle admission while the modal review is open. No running
        # work is interrupted, and no recommendation is applied on Cancel.
        self._installation_setup_open = True
        try:
            dialog = InstallationSetupDialog(self.current(), self.window, first_run=first_run)
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            patch = dialog.settings_patch
            if 'image_compute_mode' in patch:
                self.active_image_compute_mode = patch['image_compute_mode']
            if 'agent_model' in patch:
                if 'agent_provider' in patch:
                    self.window.apply_settings({'agent_provider': patch['agent_provider']})
                self.window.set_agent_models([patch['agent_model']])
            self.window.apply_settings(patch)
            if 'speech_models_enabled' in patch:
                self.set_speech_models_enabled(patch['speech_models_enabled'])
            self.save(patch)
            self.refresh()
            self.window.set_status('Setup saved · VM disk preference applies to installation; '
                                   'restart to apply memory allocations')
        finally:
            self._installation_setup_open = False
        if dialog.download_ids:
            self.download_models(dialog.download_ids, approved=dialog.download_approval)
