"""CPU speaker algorithms. Imported only inside the offline isolated worker."""
from __future__ import annotations
import math
import os
from .diarization import model_assets, model_fingerprint, validate_options, _MODES


def canonical_turns(rows, duration, *, label_map=None):
    """Stable first-occurrence labels, bounded to this recording only."""
    labels, result = ({} if label_map is None else label_map), []
    for start, end, label in sorted(rows, key=lambda r: (r[0], r[1], str(r[2]))):
        start, end = max(0., float(start)), min(duration, float(end))
        if not math.isfinite(start + end):
            raise ValueError("Speaker model returned nonfinite times.")
        if end <= start:
            continue
        label = labels.setdefault(str(label), f"SPEAKER_{len(labels):02d}")
        if len(labels) > 20:
            raise ValueError("Speaker model exceeded the local cluster bound.")
        result.append({"start": start, "end": end, "speaker_label": label})
    # Consecutive diart windows may split one continuous turn. Merge per label,
    # preserving simultaneous speakers and never counting overlapping time twice.
    merged = []
    for label in labels.values():
        local = []
        for row in result:
            if row["speaker_label"] != label:
                continue
            if local and row["start"] <= local[-1]["end"] + .001:
                local[-1]["end"] = max(local[-1]["end"], row["end"])
            else:
                local.append(dict(row))
        merged.extend(local)
    return sorted(merged, key=lambda r: (r["start"], r["end"], r["speaker_label"]))


def bounded_embeddings(raw_vectors, labels, backend):
    """Expose measured cluster vectors for later explicit enrollment, no match."""
    result = []
    for original, canonical in labels.items():
        values = raw_vectors.get(original)
        if values is None:
            continue
        values = [float(value) for value in values]
        if not 1 <= len(values) <= 2048 or not all(math.isfinite(v) for v in values):
            continue
        scale = max(abs(v) for v in values)
        if not scale:
            continue
        norm = math.sqrt(sum((v / scale)**2 for v in values))
        result.append({"speaker_label": canonical, "provider": backend + "-local",
                       "model_fingerprint": model_fingerprint(backend),
                       "vector": [(v / scale) / norm for v in values]})
    if len(result) > 20:
        raise ValueError("Too many speaker embedding clusters.")
    return result


class SherpaBackend:
    def __init__(self, assets, threads):
        import sherpa_onnx as s
        config = s.OfflineSpeakerDiarizationConfig(
            segmentation=s.OfflineSpeakerSegmentationModelConfig(
                pyannote=s.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(assets["segmentation"])),
                num_threads=threads, provider="cpu"),
            embedding=s.SpeakerEmbeddingExtractorConfig(model=str(assets["embedding"]), num_threads=threads, provider="cpu"),
            clustering=s.FastClusteringConfig(num_clusters=-1, threshold=.5),
            min_duration_on=.3, min_duration_off=.5)
        if not config.validate():
            raise ValueError("Invalid local sherpa speaker configuration.")
        self.model = s.OfflineSpeakerDiarization(config)
        if self.model.sample_rate != 16000:
            raise ValueError("Approved speaker model must accept 16 kHz audio.")

    def process(self, audio, cancel):
        if cancel.is_set():
            return []
        result = self.model.process(audio).sort_by_start_time()
        return canonical_turns([(r.start, r.end, r.speaker) for r in result], len(audio) / 16000)


class DiartBackend:
    def __init__(self, assets, threads):
        import numpy as np
        import torch
        import onnxruntime as ort
        from diart import SpeakerDiarization, SpeakerDiarizationConfig
        from diart.models import SegmentationModel, EmbeddingModel
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        class LocalOnnx(torch.nn.Module):
            def __init__(self, path, names, output):
                super().__init__()
                self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
                self.names, self.output = names, output

            def forward(self, *args):
                values = {name: value.detach().cpu().numpy().astype(np.float32) for name, value in zip(self.names, args)}
                return torch.from_numpy(self.session.run([self.output], values)[0])

        segmentation = SegmentationModel(lambda: LocalOnnx(assets["segmentation"], ["waveform"], "segmentation"))
        embedding = EmbeddingModel(lambda: LocalOnnx(assets["embedding"], ["waveform", "weights"], "embedding"))
        self.model = SpeakerDiarization(SpeakerDiarizationConfig(
            segmentation=segmentation, embedding=embedding, duration=5, step=.5, latency=.5,
            device=torch.device("cpu"), sample_rate=16000, max_speakers=20))

    def process(self, audio, cancel):
        import numpy as np
        import torch
        from pyannote.core import SlidingWindow, SlidingWindowFeature
        self.model.reset()  # model sessions persist; recording-local clusters do not.
        self.cluster_embeddings = []
        left, step, window = 72000, 8000, 80000
        count = math.ceil(len(audio) / step)
        padded = np.pad(audio, (left, count * step - len(audio)))
        rows = []
        with torch.inference_mode():
            for i in range(count):
                if cancel.is_set():
                    break
                data = padded[i * step:i * step + window, None]
                feature = SlidingWindowFeature(data, SlidingWindow(start=(i * step-left) / 16000,
                                                     duration=1/16000, step=1/16000))
                for annotation, _ in self.model([feature]):
                    rows.extend((turn.start, turn.end, label) for turn, _, label in annotation.itertracks(yield_label=True))
        labels = {}
        turns = canonical_turns(rows, len(audio) / 16000, label_map=labels)
        clustering = self.model.clustering
        if not cancel.is_set() and clustering.centers is not None:
            raw = {f"speaker{index}": clustering.centers[index] for index in clustering.active_centers}
            self.cluster_embeddings = bounded_embeddings(raw, labels, "diart")
        return turns


class WhisperXBackend:
    """The Community-1 diarization stage used by WhisperX, with local inputs.

    Pandora already runs faster-whisper ASR. This loads only WhisperX's speaker
    pipeline; it never requests a second ASR or alignment model from the hub.
    """
    def __init__(self, assets, threads):
        import torch
        import yaml
        from pyannote.audio import Pipeline
        config = yaml.safe_load(assets["config"].read_text(encoding="utf-8"))
        if config.get("pipeline", {}).get("name") != "pyannote.audio.pipelines.SpeakerDiarization":
            raise ValueError("Unexpected approved Community-1 pipeline class.")
        # The approved bundle uses $model/subfolder references, expanded by
        # pyannote against this local directory. Reject hub or arbitrary paths.
        params = config["pipeline"].get("params", {})
        for key in ("segmentation", "embedding", "plda"):
            if params.get(key) != "$model/" + key:
                raise ValueError("Community-1 assets must reference their approved local subfolders.")
        self.model = Pipeline.from_pretrained(str(assets["directory"]), token=False).to(torch.device("cpu"))

    def process(self, audio, cancel):
        import torch
        self.cluster_embeddings = []
        if cancel.is_set():
            return []
        with torch.inference_mode():
            output = self.model({"waveform": torch.from_numpy(audio[None, :].copy()), "sample_rate": 16000}, max_speakers=20)
        annotation = output.speaker_diarization
        labels = {}
        turns = canonical_turns([(s.start, s.end, label) for s, _, label in annotation.itertracks(yield_label=True)], len(audio) / 16000, label_map=labels)
        embeddings = getattr(output, "speaker_embeddings", None)
        if embeddings is not None:
            raw = {str(label): embeddings[index] for index, label in enumerate(annotation.labels())}
            self.cluster_embeddings = bounded_embeddings(raw, labels, "whisperx")
        return turns


def load_backend(backend, threads):
    validate_options(backend, threads)
    assets = model_assets(backend, verify=True)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(threads)
    os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
    if backend != "sherpa":
        import torch
        torch.set_num_threads(threads)
        if not getattr(load_backend, "_interop_set", False):
            torch.set_num_interop_threads(1)
            load_backend._interop_set = True
    model = {"sherpa": SherpaBackend, "diart": DiartBackend, "whisperx": WhisperXBackend}[backend](assets, threads)
    parameters = ({"clustering_threshold": .5, "min_duration_on": .3, "min_duration_off": .5, "window_shift_ratio": .1}
                  if backend == "sherpa" else {"duration": 5, "step": .5, "latency": .5, "tau_active": .6,
                     "rho_update": .3, "delta_new": 1, "gamma": 3, "beta": 10} if backend == "diart" else {"max_speakers": 20})
    return model, {"backend": backend, "mode": _MODES[backend], "model_fingerprint": model_fingerprint(backend),
                   "device": "cpu", "threads": threads, "continuous_microphone_stream": False, "parameters": parameters}
