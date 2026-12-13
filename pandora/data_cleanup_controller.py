"""User-click deletion, after the shared recovery barrier drains all writers."""
import threading


class DataCleanupMixin:
    def wipe_project_memory(self, values):
        try:
            return self._begin_recovery('purge_projects', cleanup_request=values)
        except (ValueError, RuntimeError, OSError) as exc:
            self.window.set_status('Project cleanup did not start: ' + str(exc))
            return False

    def _purge_project_work(self, state):
        from .project_cleanup import preview_project_cleanup, execute_project_cleanup
        from .vm_workspace_cleanup import preview_vm_cleanup, execute_vm_cleanup
        request = state['cleanup_request']; options = request['options']
        root = state['owned_data_root']
        plan = preview_project_cleanup(self.memory, options, data_root=root)
        vm_plan = (preview_vm_cleanup(self.memory, options, data_root=root)
                   if options['vm_files'] else None)
        if not plan.get('ready'):
            raise ValueError('Project cleanup blocked: ' + '; '.join(plan.get('blockers', ())))
        if vm_plan is not None and vm_plan.get('running_requests'):
            raise RuntimeError('A local VM task is still running. No project data was deleted.')
        result = {}
        # Keep graph ownership evidence intact until the VM has finished; a
        # failed VM pass must not erase the records needed for a safe retry.
        try:
            if vm_plan is not None:
                result['vm'] = execute_vm_cleanup(self.memory, options, request['confirmation'],
                    workers_stopped=True, data_root=root, expected_plan_id=vm_plan['plan_id'])
                if result['vm'].get('ok') is not True:
                    result['errors'] = [result['vm'].get('error') or 'Local VM cleanup did not complete.']
                    return result
            result['host'] = execute_project_cleanup(self.memory, options, request['confirmation'],
                workers_stopped=True, data_root=root, expected_plan_id=plan['plan_id'])
            if result['host'].get('status') != 'completed':
                result['errors'] = result['host'].get('errors') or ['Local project cleanup did not complete.']
        except Exception as exc:
            # Filesystem and graph work cannot be one transaction. Keep any VM
            # receipt if the following host stage fails, so partial deletion is visible.
            result['errors'] = [str(exc)]
        return result

    def delete_saved_image(self, identifier):
        from .owned_trash import validate_remove_artifact
        try:
            validate_remove_artifact({'id': identifier})
        except ValueError as exc:
            self.window.set_image_progress(str(exc))
            return False
        started = self._begin_recovery('purge_image', image_id=identifier)
        if started:
            self._deleted_image_ids.add(identifier)
        return started

    def delete_data(self, kind):
        if kind not in {'images', 'conversations'}:
            raise ValueError('Choose images or conversations.')
        return self._begin_recovery('purge_' + kind)

    def _start_data_cleanup(self):
        state = self._recovery
        try:
            self.idle._settle_storage()
            self.idle.close()
            # close() stops accounting as well as inference. Cleanup needs a
            # fresh inventory before its final durable memory checkpoint;
            # restarting only this scanner does not resume agent activity.
            self.storage.start()
            self.close_configuration_capture()
            state['phase'] = 'purging'
            self.window.set_status('Deleting local ' + state['mode'][6:] + '…')
        except Exception as exc:
            self._end_recovery('Deletion could not start: ' + str(exc))
            return

        def purge():
            try:
                from .data_cleanup import purge_image, purge_images, purge_conversations
                if state['mode'] == 'purge_projects':
                    result = self._purge_project_work(state)
                elif state['mode'] == 'purge_image':
                    result = purge_image(self.memory, state['image_id'], data_root=state['owned_data_root'])
                elif state['mode'] == 'purge_images':
                    result = purge_images(self.memory, data_root=state['owned_data_root'])
                else:
                    result = purge_conversations(self.memory)
                error = None
            except Exception as exc:
                result, error = None, str(exc)
            self.events.event.emit(dict(type='data_cleanup_result', generation=state['generation'],
                                        result=result, error=error))
        state['worker'] = threading.Thread(target=purge, name='Pandora user deletion', daemon=False)
        state['worker'].start()

    def _data_cleanup_result(self, event):
        from .config import load_settings, save_settings
        from .image_queue import ImageQueue
        state = self._recovery
        if (state is None or state['phase'] != 'purging'
                or event.get('generation') != state['generation']):
            return
        error = event.get('error')
        if state['mode'] == 'purge_projects':
            self._finish_project_cleanup(event)
            return
        if state['mode'] == 'purge_image':
            from pathlib import Path
            identifier = state['image_id']
            try:
                generated = Path(state['owned_data_root'] or self.storage.root / 'user_data') / 'generated_images'
                deleted_path = (generated / (identifier + '.png')).resolve()
                if error and deleted_path.is_file():
                    # Failed before removing the PNG: it remains selectable and
                    # must not be hidden by an in-session deletion tombstone.
                    self._deleted_image_ids.discard(identifier)
                    self.refresh_saved_images()
                    self.window.set_image_progress('Image deletion incomplete: ' + error)
                    self._end_recovery('Image deletion incomplete: ' + error + ' Idle and microphone are paused.', rebuild_idle=True)
                    return
                self.image_queue.forget_artifact(identifier)
                self.window.remove_generated_image(identifier)
                references = self.current().get('image_reference_paths', [])
                retained = [path for path in references if Path(path).resolve() != deleted_path]
                if retained != references:
                    self.window.set_image_references(retained)
                    self.settings['image_reference_paths'] = retained
                    save_settings(load_settings() | {'image_reference_paths': retained})
                self.window._chat_image_paths = [path for path in self.window._chat_image_paths
                                                 if Path(path).resolve() != deleted_path]
                self.refresh_saved_images()
                # Reload redacted references without erasing unrelated chat content.
                if self.memory_session_id:
                    from .conversation import conversation_budget
                    budget = conversation_budget(self.current())
                    self.history = self.memory.recent_messages(self.memory_session_id,
                        limit=min(50, budget['max_turns']), max_chars=budget['max_chars'])
                self.refresh_memory()
                self._active_turn = {}
            except (OSError, RuntimeError, ValueError) as exc:
                error = '; '.join(filter(None, (error, str(exc))))
            state['inventory_needed'] = True
            message = 'Image deletion incomplete: ' + error if error else 'Image permanently deleted.'
            self.window.set_image_progress(message)
            self._end_recovery(message + ' Idle and microphone are paused.', rebuild_idle=True)
            return
        # Even a partial filesystem failure invalidates cached previews/receipts.
        self.image_queue = ImageQueue()
        self._queued_image_ids.clear()
        self._conversation_image_receipts.clear()
        self._active_queued_image = None
        self.reset_image_dialog()
        self._active_turn = {}
        try:
            if state['mode'] == 'purge_images':
                self.window.clear_generated_images()
                self.window.set_image_references([])
                self.settings['image_reference_paths'] = []
                save_settings(load_settings() | {'image_reference_paths': []})
                self.refresh_saved_images()
                self.window.set_image_progress('Images deleted.' if not error else 'Image deletion incomplete: ' + error)
            else:
                self.history = []
                self.memory_session_id = None
                self._live_memory_session = self._record_memory_session = None
                self._live_speaker_id = ''
                self.primary_speaker_id = self.active_speaker_id = self.active_speaker_source = ''
                for key in ('primary_speaker_id', 'active_speaker_id', 'active_speaker_source'):
                    self.settings.pop(key, None)
                self.window.clear_chat()
                panel = self.window.memory_panel
                panel.context_preview.clear()
                panel.search.clear()
                panel.note_title.clear()
                panel.note_content.clear()
                if not self.initialize_memory():
                    raise RuntimeError('Could not initialize the empty conversation.')
            self.refresh_memory()
        except Exception as exc:
            error = '; '.join(filter(None, (error, str(exc))))
        state['inventory_needed'] = True
        message = ('Deletion incomplete: ' + error if error else
                   ('Images deleted.' if state['mode'] == 'purge_images' else
                    'Conversation memories deleted; startup prompts and configuration retained.'))
        self._end_recovery(message + ' Idle and microphone are paused.', rebuild_idle=True)

    def _finish_project_cleanup(self, event):
        """Refresh active views after scoped cleanup without resetting identity/config."""
        from pathlib import Path
        from .config import DATA
        from .image_queue import ImageQueue
        state = self._recovery
        result = event.get('result') or {}
        error = '; '.join(filter(None, [event.get('error'), *result.get('errors', ())])) or None
        options = state['cleanup_request']['options']
        try:
            self.image_queue = ImageQueue(path=Path(state['owned_data_root'] or DATA) / 'image_jobs.json', budget=self.storage)
            self._queued_image_ids.clear(); self._conversation_image_receipts.clear()
            self._active_queued_image = None
            self.reset_image_dialog()
            self._active_turn = {}
            # Begin a blank working conversation; older personal chats remain
            # stored and identity/speakers/settings are intentionally preserved.
            if options['projects'] and result.get('host', {}).get('status') == 'completed':
                self._user_update_inbox = None
                self._chat_user_update_target = None
                self.history = []
                self.memory_session_id = None
                self._live_memory_session = self._record_memory_session = None
                self.window.clear_chat()
                self._restore_memory_session(self.memory.start_session('Conversation'))
                if hasattr(self, 'refresh_user_update_ui'):
                    self.refresh_user_update_ui()
            if options['generated_images']:
                self.window.clear_generated_images()
                self.refresh_saved_images()
            panel = self.window.memory_panel
            panel.context_preview.clear(); panel.search.clear()
            panel.note_title.clear(); panel.note_content.clear()
            self.refresh_memory()
        except Exception as exc:
            error = '; '.join(filter(None, (error, str(exc))))
        state['inventory_needed'] = True
        self._last_project_cleanup = {'result': result, 'error': error, 'options': options}
        message = ('Project cleanup incomplete: ' + error if error else
                   'Selected project work deleted. Your agent’s identity, setup and protected assets were kept.')
        self._end_recovery(message + ' Idle and microphone are paused.', rebuild_idle=True)
        from .project_cleanup_ui import show_cleanup_result
        self._cleanup_result_dialog = show_cleanup_result(self.window, result, error)
