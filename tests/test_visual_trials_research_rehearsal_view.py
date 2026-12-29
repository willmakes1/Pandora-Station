"""Offscreen rehearsal display checks; no inference or environments are started."""
import base64
from copy import deepcopy
import json
import os
from dataclasses import asdict

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PyQt6.QtWidgets import QApplication

from pandora import visual_trials_view
from pandora.visual_trials_view import VisualTrialsView
from pandora.visual_trials import TrialConfig


PNG = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4////fwAJ+wP9KobjigAAAABJRU5ErkJggg==')


@pytest.fixture
def view(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(visual_trials_view, 'DATA', tmp_path)
    widget = VisualTrialsView()
    yield widget
    widget.close()
    widget.deleteLater()
    app.processEvents()


def test_research_rehearsal_is_run_local_advanced_and_off_for_new_local_runs(view):
    control = view.research_rehearsal
    assert view.advanced_panel.isAncestorOf(control)
    assert control.text() == 'Research rehearsal'
    assert 'isolated replay branch' in control.toolTip()
    assert 'not official evaluation' in control.toolTip()
    assert not control.isChecked() and control.isEnabled()
    assert view.configuration()['research_rehearsal'] is False
    assert view.configuration()['research_rehearsal_required'] is False
    assert view.rehearsal_panel.isHidden()
    before = deepcopy(view.configuration())
    settings = deepcopy(view._vision_settings)
    changes = []
    view.vision_defaults_changed.connect(changes.append)
    view.workflow_changed.connect(changes.append)
    control.setChecked(True)
    assert view.configuration() == before | {'research_rehearsal': True}
    control.setChecked(False)
    assert view.configuration() == before
    control.setChecked(True)
    assert 'not official evaluation' in view.protocol_note.text()
    assert 'isolated branch' in view.setup_summary.text()
    view.tabs.setCurrentWidget(view.watch_page)
    view.advanced_toggle.setChecked(True)
    view.advanced_toggle.setChecked(False)
    assert control.isChecked() and not changes and view._vision_settings == settings
    view.set_running(True)
    assert not control.isEnabled() and control.isChecked()
    view.set_running(False)
    assert control.isEnabled() and control.isChecked()


def test_required_rehearsal_defaults_off_and_can_be_enabled_without_other_setting_changes(view):
    required = view.research_rehearsal_required
    assert view.advanced_panel.isAncestorOf(required)
    assert required.text() == 'Rehearse each decision'
    assert not required.isChecked() and not required.isEnabled()
    assert view.configuration()['research_rehearsal_required'] is False
    settings = deepcopy(view._vision_settings)
    changed = []
    view.vision_defaults_changed.connect(changed.append)
    view.workflow_changed.connect(changed.append)
    view.research_rehearsal.setChecked(True)
    assert view.configuration()['research_rehearsal_required'] is False
    assert view.configuration()['research_rehearsal'] is True
    assert required.isEnabled()
    required.setChecked(True)
    assert view.configuration()['research_rehearsal_required'] is True
    assert 'each eligible decision' in view.setup_summary.text()
    view.set_running(True)
    assert required.isChecked() and not required.isEnabled()
    view.set_running(False)
    assert required.isEnabled()
    view.research_rehearsal.setChecked(False)
    assert not required.isEnabled() and view.configuration()['research_rehearsal_required'] is False
    assert not changed and view._vision_settings == settings


@pytest.mark.parametrize('mode', [True, 'rehearsal'])
def test_required_rehearsal_never_grants_branch_authority_in_competition(view, mode):
    view.research_rehearsal.setChecked(True)
    view.research_rehearsal_required.setChecked(True)
    view.mode.setCurrentIndex(view.mode.findData(mode))
    assert not view.research_rehearsal_required.isChecked()
    assert not view.research_rehearsal_required.isEnabled()
    # Programmatically checking a disabled control must not bypass the protocol.
    view.research_rehearsal_required.setChecked(True)
    assert view.configuration()['research_rehearsal_required'] is False


def test_required_run_readiness_uses_recorded_mode_not_current_setup(view, tmp_path):
    view.research_rehearsal_required.setChecked(False)
    assert not view.research_rehearsal_required.isChecked()
    config = {'research_rehearsal': True, 'research_rehearsal_required': True}
    view.observe({'type': 'started', 'config': config})
    assert view.rehearsal_status.text() == 'Enabled · each decision · waiting for assignment'
    view.set_running(False)
    assert view.rehearsal_status.text() == 'Enabled · each decision · no assignment recorded'
    assert not view.research_rehearsal_required.isChecked()
    summary = tmp_path / 'summary.json'
    summary.write_text(json.dumps({'results': [], 'status': 'finished', 'config': config}), encoding='utf8')
    view.load_saved_run(summary)
    assert view.rehearsal_status.text() == 'Enabled · each decision · no assignment recorded'


def test_required_rehearsal_config_defaults_roundtrip_and_rejects_orphaned_authority():
    base = dict(model_ids=('model',), environment_ids=('environment',))
    assert TrialConfig(**base).research_rehearsal_required is False
    config = TrialConfig(**base, research_rehearsal=True, research_rehearsal_required=True)
    assert TrialConfig(**asdict(config)) == config
    for changes in ({'research_rehearsal_required': 1}, {'research_rehearsal_required': True},
                    {'research_rehearsal': True, 'research_rehearsal_required': True,
                     'competition_mode': True}):
        with pytest.raises(ValueError):
            TrialConfig(**base, **changes)


@pytest.mark.parametrize('mode', [True, 'rehearsal'])
def test_competition_modes_disable_and_clear_research_rehearsal(view, mode):
    view.research_rehearsal.setChecked(True)
    view.mode.setCurrentIndex(view.mode.findData(mode))
    assert not view.research_rehearsal.isChecked()
    assert not view.research_rehearsal.isEnabled()
    assert view.configuration()['research_rehearsal'] is False
    # Even a programmatic check cannot add research authority to this protocol.
    view.research_rehearsal.setChecked(True)
    assert view.configuration()['research_rehearsal'] is False
    view._refresh_control_modes()
    view.mode.setCurrentIndex(view.mode.findData(False))
    assert view.research_rehearsal.isEnabled()
    assert not view.research_rehearsal.isChecked()


@pytest.mark.parametrize('event_key', ['type', 'kind'])
def test_rehearsal_events_keep_frames_scores_and_live_decisions_separate(view, event_key):
    view.frame.set_frame(PNG)
    view.status.setText('Live decision in progress')
    view.counters.setText('Live moves: 7')
    view.action.setText('Live action')
    view.totals.setText('Live score: 50%')
    view.level_metrics['total_actions'].setText('7')
    live = (view.frame._source.cacheKey(), view.status.text(), view.counters.text(),
            view.action.text(), view.totals.text(), view.level_metrics['total_actions'].text())
    event = {event_key: 'rehearsal', 'status': 'completed', 'question': 'Does the sample move?',
        'result': 'mismatched', 'reason': 'The sample stayed still.', 'replayed_actions': 7,
        'branch_actions': 2, 'keyframes': [{'frame_png': PNG, 'width': 1, 'height': 1}] * 5,
        'frame_png': PNG, 'moves': 99, 'competition_scorecard': {'status': 'available', 'score_percent': 99},
        'level_progress': {'current': {'total_actions': 99}}}
    before = deepcopy(event)
    view.observe(event)
    assert not view.rehearsal_panel.isHidden()
    assert view.rehearsal_status.text() == 'Completed · mismatched'
    assert 'Does the sample move?' in view.rehearsal_details.text()
    assert 'The sample stayed still.' in view.rehearsal_details.text()
    assert 'Replayed: 7 actions · Branch: 2 actions' in view.rehearsal_details.text()
    assert not view.rehearsal_panel.findChildren(visual_trials_view.TrialFrame)
    assert view._rehearsal_preview is None
    assert (view.frame._source.cacheKey(), view.status.text(), view.counters.text(),
            view.action.text(), view.totals.text(), view.level_metrics['total_actions'].text()) == live
    assert view.results == [] and view.level_results == [] and event == before


@pytest.mark.parametrize('status', ['queued', 'scheduled', 'replaying', 'running', 'completed',
                                  'cancelled', 'failed', 'error', 'unavailable', 'checkpoint', 'handoff'])
def test_rehearsal_status_updates_preserve_public_question_without_model_calls(view, status):
    view.observe({'type': 'rehearsal', 'status': 'queued', 'question': 'Is the sample visible?'})
    event = {'type': 'rehearsal', 'status': status, 'replayed_actions': 3, 'branch_actions': 1}
    if status in ('queued', 'scheduled'):
        event['question'] = 'Is the sample visible?'
    if status == 'completed':
        event['result'] = 'matched'
    view.observe(event)
    assert view.rehearsal_status.text().startswith(status.capitalize())
    assert 'Is the sample visible?' in view.rehearsal_details.text()
    assert 'Replayed: 3 actions · Branch: 1 actions' in view.rehearsal_details.text()


def test_new_rehearsal_and_clear_results_discard_previous_branch_display(view):
    view.observe({'kind': 'rehearsal', 'status': 'completed', 'result': 'inconclusive',
        'question': 'Old question', 'reason': 'Old reason',
        'keyframes': [{'frame_png': PNG, 'width': 1, 'height': 1}]})
    view.observe({'kind': 'rehearsal', 'status': 'queued', 'question': 'New question'})
    assert view.rehearsal_status.text() == 'Queued'
    assert view.rehearsal_details.text() == 'Question: New question'
    assert not view.rehearsal_panel.findChildren(visual_trials_view.TrialFrame)
    view.clear_results()
    assert view.rehearsal_panel.isHidden() and view.rehearsal_details.text() == ''
    assert view.rehearsal_status.text() == 'No rehearsal yet'


def test_rehearsal_public_text_is_plain_and_bounded(view):
    view.observe({'kind': 'rehearsal', 'status': 'running', 'question': '<b>' + 'x' * 1000,
        'reason': 'y' * 1000, 'keyframes': [{'frame_png': b'not an image'}]})
    assert '<b>' in view.rehearsal_details.text()
    assert len(view.rehearsal_details.text()) < 1300
    assert not view.rehearsal_panel.findChildren(visual_trials_view.TrialFrame)


def test_enabled_run_shows_waiting_without_assigning_or_changing_controls(view):
    view.research_rehearsal.setChecked(False)
    assert not view.research_rehearsal.isChecked()
    requests = []
    view.run_requested.connect(requests.append)
    view.observe({'type': 'started', 'config': {'research_rehearsal': True}})
    assert not view.rehearsal_panel.isHidden()
    assert view.rehearsal_status.text() == 'Enabled · waiting for assignment'
    assert view.rehearsal_details.text() == ''
    assert not view.rehearsal_panel.findChildren(visual_trials_view.TrialFrame)
    assert not view.research_rehearsal.isChecked() and not requests
    view.set_running(False)
    assert view.rehearsal_status.text() == 'Enabled · no assignment recorded'


@pytest.mark.parametrize(('config', 'label'), [
    ({'research_rehearsal': False}, 'Disabled for this run'),
    ({'research_rehearsal': True, 'competition_mode': True}, 'Unavailable for this protocol'),
    ({'competition_rehearsal': True}, 'Unavailable for this protocol'),
    ({}, 'Availability not recorded'),
])
def test_new_run_readiness_clears_previous_branch_and_uses_recorded_config(view, config, label):
    view.research_rehearsal.setChecked(True)
    view.observe({'type': 'rehearsal', 'status': 'completed', 'question': 'Previous branch',
                  'keyframes': [{'frame_png': PNG}]})
    view.observe({'type': 'started', 'config': config})
    assert not view.rehearsal_panel.isHidden()
    assert view.rehearsal_status.text() == label
    assert view.rehearsal_details.text() == ''
    assert not view.rehearsal_panel.findChildren(visual_trials_view.TrialFrame)
    assert view.research_rehearsal.isChecked()


def test_scheduled_branch_clears_previous_result_and_frames(view):
    view.observe({'type': 'rehearsal', 'status': 'completed', 'question': 'Old branch',
                  'result': 'matched', 'reason': 'Old result', 'keyframes': [{'frame_png': PNG}]})
    view.observe({'type': 'rehearsal', 'status': 'scheduled', 'question': 'New branch'})
    assert view.rehearsal_status.text() == 'Scheduled'
    assert view.rehearsal_details.text() == 'Question: New branch'
    assert not view.rehearsal_panel.findChildren(visual_trials_view.TrialFrame)


def test_saved_run_does_not_imply_waiting_or_lose_recorded_branch_status(view, tmp_path):
    summary = tmp_path / 'summary.json'
    summary.write_text(json.dumps({'results': [], 'status': 'finished',
        'config': {'research_rehearsal': True}}), encoding='utf-8')
    view.load_saved_run(summary)
    assert view.rehearsal_status.text() == 'Enabled · no assignment recorded'
    (tmp_path / 'events.jsonl').write_text(json.dumps({'type': 'rehearsal',
        'status': 'completed', 'question': 'Recorded question', 'result': 'inconclusive'}) + '\n', encoding='utf-8')
    view.load_saved_run(summary)
    assert view.rehearsal_status.text() == 'Completed · inconclusive'
    assert view.rehearsal_details.text() == 'Question: Recorded question'
