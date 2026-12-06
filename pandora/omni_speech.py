"""Full-suite audio handoff; no legacy ASR or TTS model is loaded here."""
from pathlib import Path
import tempfile

from .config import DATA


def stream_speech(client, text, cancel, **speech_options):
    """Decode the completed native Talker waveform into the existing PCM sink."""
    import numpy as np
    import soundfile as sf
    DATA.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='omni-speech-', dir=DATA) as folder:
        target = Path(folder) / 'reply.wav'
        result = client.synthesize(text, target, cancel=cancel, **speech_options)
        if cancel.is_set():
            return
        actual = Path(result)
        if actual.resolve() != target.resolve():
            raise RuntimeError('Omni returned an unexpected speech output path.')
        with sf.SoundFile(target) as audio:
            if audio.frames <= 0 or audio.samplerate <= 0:
                raise RuntimeError('Omni returned no speech audio.')
            for block in audio.blocks(blocksize=65536, dtype='float32', always_2d=True):
                if cancel.is_set():
                    return
                if not np.isfinite(block).all():
                    raise RuntimeError('Omni returned invalid speech samples.')
                yield block.mean(axis=1), audio.samplerate


def transcribe(client, request, cancel):
    """Accept the existing microphone/file request without loading Whisper."""
    if request.get('audio_path'):
        return client.transcribe(request['audio_path'], cancel=cancel, language=request.get('language'))
    import base64
    import numpy as np
    import soundfile as sf
    audio = np.frombuffer(base64.b64decode(request['pcm'], validate=True), dtype='<f4')
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError('Microphone audio must contain finite samples.')
    DATA.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='omni-mic-', dir=DATA) as folder:
        target = Path(folder) / 'microphone.wav'
        sf.write(target, audio, request.get('sample_rate', 16000))
        return client.transcribe(target, cancel=cancel, language=request.get('language'))
