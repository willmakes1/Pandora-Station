"""Successful JSON-commit observers and explicit modification provenance.

Observers must only enqueue work. Failure cannot turn a completed save into an
apparent failed save. No observer is registered and no history is written by default.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import itertools
import os
from pathlib import Path
import threading

COMMIT_LOCK=threading.RLock()
MAX_TRACKED_BYTES=1024*1024
_OBSERVERS={}
_SEQUENCE=itertools.count(1)
_CONTEXT=ContextVar('pandora_modification_context',default={})


def provenance(**values):
    result=dict(_CONTEXT.get())
    for key,value in values.items():
        if value is not None:
            if key not in {'actor','source','session_id','prompt_id','activity_id'} or not isinstance(value,str) or len(value)>240:
                raise ValueError('Invalid modification provenance.')
            result[key]=value
    return {'actor':'application','source':'unspecified',**result}


@contextmanager
def modification_context(actor,source,session_id=None,prompt_id=None,activity_id=None):
    token=_CONTEXT.set(provenance(actor=actor,source=source,session_id=session_id,prompt_id=prompt_id,activity_id=activity_id))
    try:yield
    finally:_CONTEXT.reset(token)


def _key(path):return os.path.normcase(str(Path(path).absolute()))


def subscribe(paths,callback):
    token=object()
    with COMMIT_LOCK:_OBSERVERS[token]=({ _key(p) for p in paths },callback)
    return token


def unsubscribe(token):
    with COMMIT_LOCK:_OBSERVERS.pop(token,None)


def observers_for(path):
    with COMMIT_LOCK:
        key=_key(path)
        return [fn for paths,fn in _OBSERVERS.values() if key in paths]


def notify_committed(callbacks,path,before,after,error=None):
    event={'path':str(Path(path).absolute()),'before':before,'after':after,
           'read_error':error,'commit_sequence':next(_SEQUENCE),'committed_at':datetime.now(timezone.utc).isoformat(),'provenance':provenance()}
    for callback in callbacks:
        try:callback(event)
        except Exception:pass
