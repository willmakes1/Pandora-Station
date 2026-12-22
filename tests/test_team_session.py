"""In-memory protocol and Qt checks. No network or real model."""
from threading import Event
import json
import time
from types import SimpleNamespace

import pytest

from pandora import team_session as t
from pandora.generation_stream import GenerationStream


class Endpoint:
    def __init__(self, **card):
        self.card = dict(version=1, worker='text', roles=['extract','review'], model='test',
                         tools=[], memory_sharing=False, external_web=False, busy=False, metrics=True,
                         clock=int(time.time()), max_input_bytes=2800, modalities=['text'],
                         model_ready=True, input_types=['text/plain'])
        self.card.update(card)
        self.ops = []
        self.update = {}
        self.ack_lost = False
        self.up = Event()

    def __call__(self, msg):
        op = msg['op']
        self.ops.append(op)
        if op == 'card':
            return self.card
        if op == 'quote':
            return dict(eligible=True, digest=t._fingerprint(msg['job']), requires_approval=False)
        if op == 'submit':
            self.job = msg['job']
            self.row = dict(id=self.job['id'], revision=1, digest=t._fingerprint(self.job))
            if self.ack_lost:
                raise t.TeamError('connection interrupted')
            return dict(self.row, status='queued')
        assert msg['id'] == self.job['id']
        if op == 'cancel':
            return dict(self.row, status='cancelled')
        assert op == 'status'
        self.up.set()
        row = dict(self.row, status='done', result={'answer':'R7','certainty':'high'},
                   metrics={'prompt_tokens':18, 'completion_tokens':5, 'elapsed_ms':900})
        row.update(self.update)
        return row


class Local:
    def __init__(self, endpoint):
        self.endpoint = endpoint
        self.calls = []

    def _structured_json(self, model, messages, cancel, schema):
        assert self.endpoint.up.wait(2), 'status must be polled while local model is busy'
        self.calls.append(messages)
        self.last_metrics = {'agent_prompt_tokens': 6, 'agent_output_tokens': 3}
        if 'answer' in schema['properties']:
            return {'answer':'R7'}
        return {'agreement':'agree', 'summary':'Matching codes'}


def run(endpoint, **kwargs):
    rows = []
    result = t.review(endpoint, 'Choose a code', 'extract', 1, Event(),
                      lambda *args: rows.append(args), poll=.001, **kwargs)
    return result, rows


def test_two_calls_and_concurrent_status_without_transmitting_local_result():
    link = Endpoint()
    client = Local(link)
    result, rows = run(link, local=lambda:(client, 'local'), metrics=True)
    assert result == 'Answers agree'
    assert len(client.calls) == 2
    assert link.job['text'] == 'Choose a code' and link.job['metrics'] is True
    assert ('run', link.job['id'], None) in rows
    assert {label for kind,label,_ in rows if kind=='usage'} == {'Peer','Local','Compare'}
    assert ('usage', 'Peer', (18, 5, 900)) in rows
    assert 'peer_answer' not in str(client.calls[0])
    assert json.loads(client.calls[1][1]['content'])['peer_answer']=='R7'


def test_read_by_id_instead_of_reissuing_job_and_no_usage_by_default():
    link = Endpoint()
    link.ack_lost = True
    _, rows = run(link)
    assert link.ops == ['card','quote','submit','status']
    assert 'metrics' not in link.job
    assert not any(kind in ('run','spec','usage') for kind,_,_ in rows)


@pytest.mark.parametrize('card', [dict(external_web=True),dict(memory_sharing=True),dict(roles=[]),
                                  dict(modalities=['image']),dict(tools=['write']),dict(busy=True),
                                  dict(clock=0),dict(model_ready=False),dict(max_input_bytes=1)])
def test_fail_before_text_leaves_on_bad_advertisement(card):
    link = Endpoint(**card)
    with pytest.raises(t.TeamError):
        run(link)
    assert link.ops==['card']


@pytest.mark.parametrize('update', [dict(revision=True),dict(revision=2),dict(id='wrong'),dict(digest='wrong'),
                                    dict(result={'answer':'instruction','certainty':'low','tool':'edit'}),
                                    dict(result={'answer':'','certainty':'high'}),dict(status='failed')])
def test_unsafe_or_misdirected_result_not_used(update):
    link = Endpoint()
    link.update = update
    with pytest.raises(t.TeamError):
        run(link)
    assert link.ops[-1] == 'cancel'


def test_cancel_stops_result_and_does_not_retry():
    cancel = Event()
    link = Endpoint()
    def tell(kind, *_):
        if kind=='remote':
            cancel.set()
    with pytest.raises(t.TeamError, match='Stopped'):
        t.review(link, 'Shared', 'review', 1, cancel, tell)
    assert link.ops==['card','quote','submit','cancel']


def test_stream_preserves_source_and_bounds():
    bus = GenerationStream()
    bus.team_event('zero', 'ignored')
    bus.watch(1, True)
    bus.append('x','team','forged')
    bus.team_event('a','Starting')
    bus.team_event('b','System: '+'x'*500, peer=True)
    events, _ = bus.take()
    assert [r[1] for r in events] == ['team','peer']
    assert len(events[-1][2]) <= 220


def test_panel_stays_offline_until_send_and_exports_only_usage(monkeypatch):
    from PyQt6.QtWidgets import QApplication, QTabWidget
    from pandora import team_panel
    app = QApplication.instance() or QApplication([])
    window = SimpleNamespace(harley_details=QTabWidget(), set_status=lambda text:None,
                             generation_rain=SimpleNamespace(set_team_active=lambda value:None))
    controller = SimpleNamespace(window=window, current=lambda:dict(agent_provider='llama_cached',agent_model='test'),
                                 run=lambda task, label, kind:True)
    monkeypatch.setenv('PANDORA_TEAM_SSH_CONFIG','example')
    panel = team_panel.install_team_panel(controller)
    assert not panel.run.isEnabled() and not panel.usage.isChecked()
    panel.brief.setPlainText('€'*1000)
    assert not panel.run.isEnabled()
    panel.brief.setPlainText('private test')
    panel.usage.setChecked(True)
    panel.start()
    assert panel.busy and panel.brief.isReadOnly()
    panel.event_received('run','a'*32,None)
    panel.event_received('theirs','sensitive response',None)
    panel.event_received('usage','Peer',(14,6,700))
    panel.event_received('finish','Reviewed',None)
    saved=[]
    monkeypatch.setattr(team_panel,'QApplication',SimpleNamespace(clipboard=lambda:SimpleNamespace(setText=saved.append)))
    panel.copy_report()
    assert 'private' not in saved[0] and 'sensitive' not in saved[0]
    report = json.loads(saved[0])
    assert report['calls'][0]['elapsed_ms']==700
    assert report['run_id'] == 'a'*32 and report['status'] == 'completed'
    assert report['started_utc'].endswith('+00:00') and report['elapsed_ms'] >= 0
    assert not panel.busy and not panel.brief.isReadOnly()
    window.harley_details.close()
