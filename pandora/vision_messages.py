"""Bounded explicitly selected local images; no URLs, video or remote fetches."""
import base64
import io
from pathlib import Path

MAX_IMAGES=2
MAX_SOURCE_BYTES=12*1024*1024
MAX_SOURCE_PIXELS=16_000_000
MAX_EDGE=768
MAX_ENCODED_BYTES=1024*1024


class MultimodalTextBudgetError(ValueError):
    """Text exceeds the caller's context budget, not an image safety boundary."""


def provider_supports_images(provider, model=None):
    """Explicit UI capability, not a claim that a model has finished loading."""
    if provider == 'gemma_local':
        return True
    if provider == 'qwen3_omni':
        from .omni_cache import MODEL_ID
        return model == MODEL_ID
    if provider == 'llama_cached':
        from .cached_llama import VISION_PROJECTORS
        return model in VISION_PROJECTORS
    return False


def settings_support_images(settings, *, vision_defaults=None):
    """Native pixels or an explicitly configured local perception sidecar.

    Views can pass their cached recommendation to avoid inventory I/O during
    control refreshes. This is capability discovery, never a model load.
    """
    if provider_supports_images(settings.get('agent_provider'), settings.get('agent_model')):
        return True
    if vision_defaults is None:
        from .vision_defaults import resolve_settings_vision
        vision_defaults = resolve_settings_vision(settings)
    return bool(vision_defaults.get('visual_observer_model'))


def text_only_content(content):
    """Safe transcript/context preview; never stringify pixels or image URLs."""
    if not isinstance(content,list):
        return str(content)
    text='\n'.join(block['text'] for block in content if isinstance(block,dict)
                   and block.get('type')=='text' and isinstance(block.get('text'),str))
    count=sum(isinstance(block,dict) and block.get('type')=='image_url' for block in content)
    return text+(f'\n[{count} attached image(s); pixels are not retained in chat history.]' if count else '')


def _decode_image(data, *, prepared=False):
    from PIL import Image, ImageOps
    if not isinstance(data,bytes) or not 0<len(data)<= (MAX_ENCODED_BYTES if prepared else MAX_SOURCE_BYTES):
        raise ValueError('Image bytes exceed the local image limit.')
    with Image.open(io.BytesIO(data)) as source:
        if source.format not in {'PNG','JPEG','WEBP'} or getattr(source,'is_animated',False):
            raise ValueError('Choose a still PNG, JPEG or WebP image.')
        width,height=source.size
        if not width or not height or width*height>MAX_SOURCE_PIXELS:
            raise ValueError('Image exceeds the local pixel limit.')
        if prepared:
            if max(width,height)>MAX_EDGE:raise ValueError('Image must be prepared at the bounded resolution.')
            source.verify();return data
        image=ImageOps.exif_transpose(source).convert('RGB')
        image.thumbnail((MAX_EDGE,MAX_EDGE),Image.Resampling.LANCZOS)
        output=io.BytesIO();image.save(output,format='JPEG',quality=85,optimize=True)
        encoded=output.getvalue()
        if len(encoded)>MAX_ENCODED_BYTES:raise ValueError('Prepared image exceeds the encoded byte limit.')
        return encoded


def _checked_image(data, *, prepared=False):
    from PIL import Image
    try:
        return _decode_image(data,prepared=prepared)
    except (OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise ValueError('Image is corrupt or exceeds the safe decoder bounds.') from exc


def local_image_message(text, paths):
    from .storage_budget import _network_path, _reparse
    if not isinstance(text,str) or not text.strip() or len(text)>16000:raise ValueError('Supply a bounded image question.')
    if not isinstance(paths,(list,tuple)) or not 1<=len(paths)<=MAX_IMAGES:raise ValueError('Select one or two local images.')
    content=[{'type':'text','text':text}]
    for value in paths:
        if not isinstance(value,(str,Path)) or '://' in str(value):raise ValueError('Only explicit local image paths are allowed.')
        path=Path(value).expanduser()
        if not path.is_absolute() or _network_path(path):raise ValueError('Image path must be absolute and local.')
        for part in reversed((path,*path.parents)):
            if _reparse(part.lstat()):raise ValueError('Choose a direct local image path, not a link or junction.')
        path=path.resolve()
        if _network_path(path) or not path.is_file() or path.stat().st_size>MAX_SOURCE_BYTES:raise ValueError('Local image is missing or too large.')
        with path.open('rb') as source:data=source.read(MAX_SOURCE_BYTES+1)
        encoded=_checked_image(data)
        content.append({'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+base64.b64encode(encoded).decode('ascii')}})
    return {'role':'user','content':content}


def validate_content(content, *, max_text_chars=16000):
    if type(max_text_chars) is not int or max_text_chars < 1:
        raise ValueError('Multimodal text needs a positive context character budget.')
    # Permit one adjacent identity label per image, retaining the same image/byte limits.
    if not isinstance(content,list) or not 1<=len(content)<=MAX_IMAGES*2:raise ValueError('Unsupported multimodal content.')
    result=[];images=0;text_chars=0;encoded_bytes=0
    for block in content:
        if not isinstance(block,dict):raise ValueError('Image/text blocks must be objects.')
        if set(block)=={'type','text'} and block['type']=='text' and isinstance(block['text'],str):
            text_chars+=len(block['text']);result.append(dict(block));continue
        if set(block)!={'type','image_url'} or block['type']!='image_url' or not isinstance(block['image_url'],dict) or set(block['image_url'])!={'url'}:
            raise ValueError('Only bounded text and local embedded images are supported.')
        url=block['image_url']['url']
        if not isinstance(url,str) or len(url)>MAX_ENCODED_BYTES*4//3+128:raise ValueError('Encoded image is oversized.')
        if not url.startswith(('data:image/jpeg;base64,','data:image/png;base64,')):raise ValueError('Remote image URLs are prohibited.')
        try:data=base64.b64decode(url.split(',',1)[1],validate=True)
        except Exception as exc:raise ValueError('Invalid embedded image encoding.') from exc
        _checked_image(data,prepared=True);images+=1;encoded_bytes+=len(data)
        result.append({'type':'image_url','image_url':{'url':url}})
    if images>MAX_IMAGES:raise ValueError('Multimodal message exceeds its image count bounds.')
    if text_chars>max_text_chars:
        raise MultimodalTextBudgetError('Multimodal text exceeds the configured context character budget.')
    return result,text_chars,images,encoded_bytes
