"""Preserve an observed closed run as evidence, never adopt its generated plan."""
import argparse
import hashlib
import html
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('transcript', type=Path)
    args = parser.parse_args()
    print(json.dumps(record_review(args.transcript)))


def record_review(transcript, *, memory=None, report=None):
    from pandora.config import DATA
    data_root = Path(DATA).resolve()
    path = Path(transcript).resolve()
    if not path.is_relative_to((data_root/'collaboration/work_sessions').resolve()):
        raise ValueError('Expected an owned work transcript')
    if report is None:
        if path.stat().st_size > 4_000_000:
            raise ValueError('Oversized transcript')
        report = json.loads(path.read_bytes())
    if report.get('closed') is not True or report.get('admission_closed') is not True:
        raise ValueError('Require a closed session and closed work admission')
    with path.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    receipt_path = path.parent/'memory_receipt.json'
    runs = sum((row.get('action') or {}).get('action') == 'run_python' for row in report['turns'])
    quality = ('No verified finish. Message/file operations do not prove a completed task.'
               if not report['verified_finish'] else
               'Execution/readback evidence passed the controller gate; test quality and full goal correctness remain limited to the observed checks.')
    chose_wait = report['outcome'] == 'model_chose_wait'
    if chose_wait:
        quality = 'A peer chose to wait. The session ended without claiming a verified task.'
    if not receipt_path.exists():
        from pandora.memory import MemoryStore, _rows
        owned = memory is None
        if owned:
            memory = MemoryStore()
        try:
            with memory._operation() as connection:
                saved = _rows(connection,'MATCH(a:Activity) RETURN a.payload AS payload ORDER BY a.updated_epoch DESC LIMIT 100')
            activity = next((json.loads(row['payload']) for row in saved
                if json.loads(row['payload']).get('context',{}).get('peer_session_id')==report['session_id']),None)
            activity = activity or memory.create_activity({'type':'peer_work_session','peer_session_id':report['session_id'],
                'description':'Observed bounded joint work using actual VM tools; see recorded outcome.',
                'transcript_sha256':digest},now=time.time(),manual=True)
            memory.transition_activity(activity['id'],now=time.time(),run_token=activity['run_token'],
                status='completed' if report['verified_finish'] or chose_wait else 'failed',
                result={'kind':'peer_work_session','outcome':report['outcome'],'verified_finish':report['verified_finish'],
                    'python_runs':runs,'tool_calls':report['tool_calls'],'quality_note':quality,
                    'transcript':str(path.relative_to(data_root)),'transcript_sha256':digest,
                    'interpretation':'Only observed operations and receipts are evidence; no new agenda adopted.'},
                reason=report['outcome'],summary=quality if report['verified_finish'] or chose_wait else None)
            receipt_path.write_text(json.dumps({'activity_id':activity['id'],'transcript_sha256':digest,
                'agenda_changes':0},indent=2),encoding='utf8')
        finally:
            if owned:
                memory.close()
    elif json.loads(receipt_path.read_text('utf8'))['transcript_sha256'] != digest:
        raise ValueError('Previously recorded transcript changed')
    esc = lambda value: html.escape(str(value), quote=True)
    rows=[]
    for row in report['turns']:
        action=row.get('action') or {};result=row.get('result') or {}
        changed=result.get('before_manifest') != result.get('after_manifest')
        status='changed files' if result.get('ok') and changed else 'no file change' if result.get('ok') else result.get('error_type','incomplete')
        rows.append('<article><b>%s · %s</b><small>%ss · %s</small><p>%s</p></article>' % (
            esc(row['actor']),esc(action.get('action','interrupted')),esc(row.get('elapsed_seconds','')),esc(status),esc(action.get('summary',''))))
    artifacts=[]
    folder=path.parent/'workspace'
    if folder.exists():
        for item in sorted(folder.rglob('*')):
            if item.is_file() and not item.is_symlink() and item.stat().st_size<=65536:
                artifacts.append('<details><summary>%s</summary><pre>%s</pre></details>' % (
                    esc(item.relative_to(folder)),esc(item.read_text('utf8'))))
    minutes=round((report['ended_epoch']-report['started_epoch'])/60,2)
    document='''<!doctype html><html><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'"><title>Harley · Joint work</title>
<style>body{background:#11151e;color:#e9edf5;font:16px/1.6 'Segoe UI',sans-serif;margin:36px auto;max-width:900px;padding:0 24px}h1{font-size:28px}h1 span{color:#ed3656}article,details{background:#1b2230;border:1px solid #33445c;border-radius:12px;padding:16px;margin:12px 0}small{display:block;color:#a6b9cd}pre,p{white-space:pre-wrap;overflow-wrap:anywhere}aside{border-left:4px solid #e5aa58;padding:12px}summary{cursor:pointer}</style>
<h1><span>♦</span> Joint work</h1><aside>%s · %s minutes<br>%s</aside>%s<h2>Saved artifact</h2>%s
<footer>Public actions and observed results. No model prompts or hidden reasoning displayed. Session %s.</footer></html>''' % (
        esc(report['outcome']),minutes,esc(quality),''.join(rows),''.join(artifacts),esc(report['session_id']))
    (path.parent/'review.html').write_text(document,encoding='utf8')
    (data_root/'collaboration/latest_review.html').write_text(document,encoding='utf8')
    return {'recorded':str(receipt_path),'review':str(path.parent/'review.html'),'verified_finish':report['verified_finish']}


if __name__=='__main__':main()
