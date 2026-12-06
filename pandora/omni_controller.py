"""Resident Omni reasoning/speech with selectable cached or native hearing."""
from .omni_profile import PROVIDER


class OmniControllerMixin:
    @staticmethod
    def _uses_omni(settings):
        return settings.get('agent_provider') == PROVIDER

    @staticmethod
    def _uses_native_omni_asr(settings):
        return settings.get('agent_provider') == PROVIDER and settings.get('omni_asr_backend', 'whisper') == 'native'

    def _release_omni_compute(self):
        client = getattr(self, 'omni_agent', None)
        if client is not None:
            client.close()
        resident = getattr(self, 'resident_reasoning', None)
        if resident and resident[0][0] == PROVIDER:
            self.resident_reasoning = None
        self._omni_owns_compute = False

    def _prepare_omni_compute(self, settings):
        if getattr(self, '_omni_gpu_image_active', False):
            raise RuntimeError('The GPU image job is using Omni’s GPU. Omni resumes after that image finishes.')
        if getattr(self, '_omni_owns_compute', False):
            if self._uses_native_omni_asr(settings) and getattr(self, '_omni_asr_backend', None) != 'native':
                self.asr.stop()
            self._omni_asr_backend = settings.get('omni_asr_backend', 'whisper')
            return
        # Selection/discovery may happen while the approved download is still
        # incomplete. Check local readiness before evicting working models.
        ready = self.client(settings).status()
        if ready.get('ready') is not True:
            raise RuntimeError(ready.get('error') or 'The complete local Omni cache and runtime are not ready.')
        image = getattr(self, 'image_runtime', None)
        if image is not None and getattr(image, 'compute_mode', 'cpu') != 'cpu':
            job = getattr(self, 'image_job', None)
            if job is not None and job.is_alive():
                raise RuntimeError('Wait for the GPU image job before loading the full Omni suite.')
        # Inspect in-flight ownership before retiring any resident model.
        self._release_idle_vision_for_roles(settings, ('reasoning', 'speech', 'studio', 'image'))
        for name in ('speech', 'live_speech', 'training') + (('asr',) if self._uses_native_omni_asr(settings) else ()):
            runtime = getattr(self, name, None)
            if runtime is not None:
                runtime.stop()
        self.voice_key = self.live_voice_key = None
        self._studio_gpu_active = False
        self._studio_stopped_for_mode = True
        resident = getattr(self, 'resident_reasoning', None)
        if resident and resident[0][0] != PROVIDER:
            if resident[0][0] == 'llama_cached':
                resident[1].server.close()
            else:
                resident[1].unload(resident[0][2])
            self.resident_reasoning = None
        for name in ('cached_llama', 'native_agent', 'gemma_agent'):
            runtime = getattr(self, name, None)
            if runtime is not None:
                runtime.close()
        if image is not None and getattr(image, 'compute_mode', 'cpu') != 'cpu':
            image.close()
            self.image_runtime = None
        self._omni_owns_compute = True
        self._omni_asr_backend = settings.get('omni_asr_backend', 'whisper')

    def _transcription_events(self, settings, request, cancel):
        if self._uses_native_omni_asr(settings):
            from .omni_speech import transcribe
            client = self.reasoning_client(settings)
            text = transcribe(client, dict(request, language=settings.get('asr_language', 'en')), cancel)
            if not cancel.is_set():
                yield {'type': 'transcript', 'text': text}
            return
        if self._uses_omni(settings):
            self._omni_asr_backend = 'whisper'
        model = settings.get('asr_path') or str(self.cache.resolve('asr_small'))
        yield from self.asr.request(dict(request, action='asr', model_path=model,
            **self._speaker_options(settings), language=settings.get('asr_language', 'en'),
            device=self._asr_device(settings), cuda_library_path=settings.get('asr_cuda_library_path', ''),
            cpu_threads=settings.get('asr_threads', 12)), cancel=cancel)
