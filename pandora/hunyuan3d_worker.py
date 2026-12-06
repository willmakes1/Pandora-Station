"""Hunyuan3D shape worker. Runs inside .venv-hunyuan3d, one JSON request per stdin line.

family 2.1: Hunyuan3D-2.1 (hy3dshape), one image. family 2mv: Hunyuan3D-2mv (hy3dgen), a
{front, left, back, right} set of views, any subset with a front. Started by
pandora/hunyuan3d_runtime.py with PYTHONPATH holding the pinned source of that family and this
project root. Network is blocked before ML imports; the checkpoint, config and
background-removal weights are read from local files only.

Events on stdout (one JSON object per line):
  {"event": "ready", ...}  {"event": "progress", "text": ...}
  {"event": "result", ...}  {"event": "error", "message": ..., "error_type": ...}
"""
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(1, str(ROOT))
from pandora.offline import enforce_offline  # noqa: E402  (stdlib-only module)

enforce_offline()
_OUT = sys.stdout
sys.stdout = sys.stderr          # library prints never corrupt the event stream


def emit(event, **values):
    _OUT.write(json.dumps(dict(event=event, **values), ensure_ascii=False) + '\n')
    _OUT.flush()


def z_up(mesh):
    """glTF meshes are Y-up; STL for Blender/geometry_check is written Z-up."""
    import numpy as np
    rotated = mesh.copy()
    rotated.apply_transform(np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float))
    return rotated


def subject_frame(image):
    """Where the isolated subject sits in the RGBA image the model will see."""
    alpha = image.getchannel('A').point(lambda v: 255 if v > 127 else 0)
    width, height = image.size
    box = alpha.getbbox()
    if box is None:
        return {'coverage': 0., 'touches_edge': []}
    margin = max(2, round(min(width, height) * .005))
    edges = [name for name, hit in (('left', box[0] <= margin), ('top', box[1] <= margin),
                                    ('right', box[2] >= width - margin), ('bottom', box[3] >= height - margin)) if hit]
    return {'coverage': round(alpha.histogram()[255] / (width * height), 4), 'touches_edge': edges,
            'box': [round(box[0] / width, 3), round(box[1] / height, 3), round(box[2] / width, 3), round(box[3] / height, 3)]}


def part_sizes(mesh, limit=8):
    """Largest separate bodies, Z-up extents and share of faces; empty for a single body."""
    if int(getattr(mesh, 'body_count', 1) or 1) < 2:
        return []
    rotated = z_up(mesh)
    total = max(1, len(rotated.faces))
    pieces = sorted(rotated.split(only_watertight=False), key=lambda piece: -len(piece.faces))
    return [{'faces': int(len(piece.faces)), 'share': round(len(piece.faces) / total, 3),
             'extents_z_up': [round(float(v), 4) for v in piece.extents]} for piece in pieces[:limit]]


def quality_warnings(frame, watertight, bodies, parts=()):
    """Objective signs that a generated mesh is a weak starting point and what to do next."""
    warnings = []
    if frame['coverage'] >= .98:
        warnings.append('Almost the whole frame was kept as the subject, so the mesh includes the background; '
                        "use remove_background='auto' or 'remove', or an isolated image on a plain background.")
    elif frame['touches_edge']:
        warnings.append(f"The subject reaches the {', '.join(frame['touches_edge'])} edge of the image, so that part is "
                        'probably cut off in the mesh; use an isolated view with clear margin around the whole subject.')
    if not watertight:
        warnings.append('The surface is not closed: run harley_blender.remesh(obj, voxel_size) before Booleans or printing.')
    if bodies > 1:
        large = sum(part['share'] >= .15 for part in parts)
        if large >= 2:
            warnings.append(f'{large} large separate parts (see parts), for example a pair or set: each is a whole item. '
                            'harley_blender.split_parts gives one object per part, so one can be refined and mirrored or '
                            'copied, or each kept; measure and scale each item, not the group\'s bounding box.')
        if bodies > large:
            warnings.append(f'{bodies - large} small loose pieces: usually background leftovers to delete after '
                            'harley_blender.split_parts.' if parts else
                            f'{bodies} separate parts: check them in Blender before scaling.')
    return warnings


def view_warnings(frames):
    """Cropping or unseparated background in the side and back views (the front is checked as before)."""
    warnings = []
    for view, frame in frames.items():
        if view == 'front':
            continue
        if frame['coverage'] >= .98:
            warnings.append(f'The {view} view kept almost the whole frame as the subject, so its background is in '
                            'the shape; give that view a plain background or regenerate it.')
        elif frame['touches_edge']:
            warnings.append(f"The {view} view reaches the {', '.join(frame['touches_edge'])} edge of its image, so that "
                            'side is probably cut off; regenerate that view with margin around the whole subject.')
    return warnings


class Worker:
    def __init__(self, mode, dtype, checkpoint, config, threads, family='2.1'):
        self.mode, self.dtype_name = mode, dtype
        self.checkpoint, self.config, self.threads = checkpoint, config, threads
        self.family = family
        self.pipeline = None
        self.remover = None
        self.flashvdm = False

    def load(self):
        import torch
        torch.set_num_threads(max(1, self.threads))
        dtype = getattr(torch, self.dtype_name)
        started = time.perf_counter()
        if self.family == '2mv':
            from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
            emit('progress', text='Loading Hunyuan3D-2mv shape model into RAM')
            # safetensors: plain tensors, no pickled code; DiT, VAE and DINOv2 encoder come from this one file.
            pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_single_file(
                ckpt_path=self.checkpoint, config_path=self.config, device='cpu', dtype=dtype, use_safetensors=True)
        else:
            from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline
            emit('progress', text='Loading Hunyuan3D-2.1 shape model into RAM')
            pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_single_file(
                ckpt_path=self.checkpoint, config_path=self.config, device='cpu', dtype=dtype)
        if self.mode == 'offload':
            # The 3.3B DiT does not fit a 6 GB card in fp16: keep the small image
            # encoder and VAE on the GPU and stream DiT layers from RAM each step.
            from accelerate import cpu_offload
            device = torch.device('cuda')
            pipeline.conditioner.to(device)
            pipeline.vae.to(device)
            cpu_offload(pipeline.model, execution_device=device)
            pipeline.device = device
        self.pipeline = pipeline
        return round(time.perf_counter() - started, 3)

    def place(self):
        """exclusive: weights live in RAM between jobs so the reasoner can reuse the GPU."""
        if self.mode == 'exclusive':
            self.pipeline.to('cuda')

    def release(self):
        import torch
        if self.mode == 'exclusive' and self.pipeline is not None:
            self.pipeline.to('cpu')
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def decoder(self, flashvdm):
        """FlashVDM (hierarchical decoding with adaptive key selection) on the model's own VAE; no download.

        The turbo variant is trained for it; it also speeds up the other variants at a small cost in detail.
        """
        if self.family != '2mv' or bool(flashvdm) == self.flashvdm:
            return
        self.pipeline.vae.enable_flashvdm_decoder(enabled=bool(flashvdm), adaptive_kv_selection=True,
                                                  topk_mode='mean', mc_algo='mc')
        self.flashvdm = bool(flashvdm)

    def background(self, image, choice):
        image = image.convert('RGBA') if image.mode != 'RGBA' else image
        transparent = image.getchannel('A').getextrema()[0] < 250
        if choice == 'keep' or (choice == 'auto' and transparent):
            return image, False
        if self.remover is None:
            from rembg import new_session
            self.remover = new_session('u2net')     # local file under U2NET_HOME; md5-checked, no download
        from rembg import remove
        return remove(image.convert('RGB'), session=self.remover, bgcolor=[255, 255, 255, 0]), True

    def generate(self, request):
        import torch
        from PIL import Image
        if self.family == '2mv':
            from hy3dgen.shapegen import FloaterRemover, DegenerateFaceRemover, FaceReducer
        else:
            from hy3dshape.postprocessors import FloaterRemover, DegenerateFaceRemover, FaceReducer
        params, timings = request['params'], {}
        sources = request.get('images') or {'front': request['image']}
        if 'front' not in sources or any(view not in ('front', 'left', 'back', 'right') for view in sources):
            raise ValueError('Views are front, left, back and right, and a front view is required.')
        if self.family != '2mv' and len(sources) > 1:
            raise ValueError('Hunyuan3D-2.1 uses one image; use the multi-view model for several views.')
        if self.pipeline is None:
            timings['load_seconds'] = self.load()
        started = time.perf_counter()
        images, frames, removed = {}, {}, False
        for view, path in sources.items():
            image, view_removed = self.background(Image.open(path), params['remove_background'])
            frames[view] = subject_frame(image)
            if frames[view]['coverage'] < .002:
                raise ValueError(f'No subject remained in the {view} view after background removal. Use a clearer '
                                 "isolated image, or a transparent PNG with remove_background='keep'.")
            images[view], removed = image, removed or view_removed
        timings['background_seconds'] = round(time.perf_counter() - started, 3)
        frame = frames['front']
        image = images if self.family == '2mv' else images['front']
        self.decoder(params.get('flashvdm', False))
        self.place()
        try:
            device = 'cpu' if self.mode == 'cpu' else 'cuda'
            generator = torch.Generator(device=device).manual_seed(params['seed'])
            total = params['steps']

            def progress(step, _t, _outputs):
                emit('progress', text=f'Shape diffusion step {step + 1}/{total}')
            started = time.perf_counter()
            meshes = self.pipeline(image=image, num_inference_steps=total, guidance_scale=params['guidance'],
                                   generator=generator, octree_resolution=params['octree_resolution'],
                                   num_chunks=request['num_chunks'], output_type='trimesh', enable_pbar=False,
                                   callback=progress, callback_steps=1)
            timings['generation_seconds'] = round(time.perf_counter() - started, 3)
        finally:
            self.release()
        mesh = meshes[0] if meshes else None
        if mesh is None or len(getattr(mesh, 'faces', ())) == 0:
            raise RuntimeError('The model produced an empty surface. Try another seed or image; on a GTX 16xx card '
                               'set mesh_dtype=float32 if fp16 produced invalid values.')
        emit('progress', text='Cleaning and reducing the mesh')
        started = time.perf_counter()
        mesh = FloaterRemover()(mesh)
        mesh = DegenerateFaceRemover()(mesh)
        mesh = FaceReducer()(mesh, max_facenum=params['face_limit'])
        scale = None
        if params.get('longest_side_mm'):
            extent = float(max(mesh.extents))
            if extent > 0:
                scale = params['longest_side_mm'] / extent
                mesh.apply_scale(scale)
        out = Path(request['output_dir'])
        out.mkdir(parents=True, exist_ok=True)
        glb, stl = out / (request['stem'] + '.glb'), out / (request['stem'] + '.stl')
        mesh.export(str(glb))
        z_up(mesh).export(str(stl))
        timings['postprocess_seconds'] = round(time.perf_counter() - started, 3)
        extents = [round(float(v), 6) for v in z_up(mesh).extents]
        watertight, bodies = bool(mesh.is_watertight), int(getattr(mesh, 'body_count', 0) or 0)
        parts = part_sizes(mesh)
        return {'glb': str(glb), 'stl': str(stl), 'background_removed': removed,
                'vertices': int(len(mesh.vertices)), 'faces': int(len(mesh.faces)),
                'watertight': watertight, 'bodies': bodies, 'subject_frame': frame, 'parts': parts,
                **({'views': list(frames), 'view_frames': frames} if self.family == '2mv' else {}),
                'warnings': quality_warnings(frame, watertight, bodies, parts) + view_warnings(frames),
                'extents_z_up': extents, 'units': 'millimetres' if scale else 'model units (about 2 across)',
                'scale_applied': scale, 'timings': timings}


def main():
    config = json.loads(sys.argv[1])
    worker = Worker(config['mode'], config['dtype'], config['checkpoint'], config['config'], config['threads'],
                    config.get('family', '2.1'))
    import torch
    emit('ready', torch=torch.__version__, cuda=torch.cuda.is_available(),
         device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu', mode=config['mode'],
         family=worker.family)
    if config['mode'] != 'cpu' and not torch.cuda.is_available():
        emit('error', message='CUDA is not available in the Hunyuan3D environment.', error_type='RuntimeError')
        return 2
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            request = json.loads(line)
            if request.get('cmd') == 'generate':
                emit('result', **worker.generate(request))
            elif request.get('cmd') == 'shutdown':
                return 0
            else:
                emit('error', message='Unknown worker command.', error_type='ValueError')
        except Exception as exc:  # report every failure; the host decides whether to restart
            traceback.print_exc()
            emit('error', message=str(exc)[:900] or type(exc).__name__, error_type=type(exc).__name__,
                 out_of_memory='out of memory' in str(exc).lower())
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
