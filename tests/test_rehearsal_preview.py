"""Offscreen display-only checks using synthetic images; no environment/model work."""
import io
import json
import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PIL import Image
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication

from pandora import visual_trials_view
from pandora.visual_trials_view import TrialFrame, VisualTrialsView


def frame_event(*, request='branch-1', status='running', color='blue', run='run-1', episode='episode-1'):
    stream = io.BytesIO()
    Image.new('RGB', (8, 8), color).save(stream, format='PNG')
    return {'type': 'rehearsal_frame', 'scope': 'rehearsal', 'request_id': request,
            'branch_id': 'isolated-' + request, 'run_id': run, 'status': status,
            'episode_id': episode,
            'question': 'Does the sample change?', 'frame_png': stream.getvalue(),
            'width': 8, 'height': 8}


@pytest.fixture
def view(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(visual_trials_view, 'DATA', tmp_path)
    value = VisualTrialsView()
    value.show()
    app.processEvents()
    yield value
    if value._rehearsal_preview is not None:
        value._rehearsal_preview.reset()
    value.close()
    value.deleteLater()
    app.processEvents()


def live(view):
    view.set_rehearsal_preview_preferences(fcm_enabled=True, model_label='Local controller')
    view.set_running(True)
    view.observe({'type': 'started', 'run_id': 'run-1', 'config': {'research_rehearsal': True}})
    view.observe({'type': 'preparing', 'run_id': 'run-1', 'episode_id': 'episode-1'})


def test_preview_preference_is_display_only_persistable_and_fcm_gated(view):
    box = view.rehearsal_preview_enabled
    assert box.text() == 'Show rehearsal window' and box.isChecked()
    assert not box.isEnabled() and view.advanced_panel.isAncestorOf(box)
    before = view.configuration()
    changed = []
    view.rehearsal_preview_changed.connect(changed.append)
    view.set_rehearsal_preview_preferences(enabled=False, fcm_enabled=True, model_label='Controller')
    assert box.isEnabled() and not box.isChecked() and changed == []
    box.setChecked(True)
    assert changed == [True] and view.configuration() == before
    view.mode.setCurrentIndex(view.mode.findData(True))
    assert not box.isEnabled() and box.isChecked()


def test_live_preview_reuses_one_window_and_never_replaces_live_game_frame(view):
    live(view)
    view.frame.set_frame(frame_event(color='green')['frame_png'])
    live_key = view.frame._source.cacheKey()
    view.observe_rehearsal_preview(frame_event())
    popup = view._rehearsal_preview
    assert popup.isVisible() and not popup.isModal()
    assert popup.testAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
    assert popup.windowFlags() & Qt.WindowType.WindowMinimizeButtonHint
    assert popup.model.text() == 'Local controller'
    assert popup.frame._source.toImage().pixelColor(0, 0).name() == '#0000ff'
    for _ in range(12):
        view.observe_rehearsal_preview(frame_event(color='red'))
    assert view._rehearsal_preview is popup
    assert popup.frame._source.toImage().pixelColor(0, 0).name() == '#ff0000'
    assert view.frame._source.cacheKey() == live_key
    assert not view.rehearsal_panel.findChildren(TrialFrame)


def test_terminal_keeps_final_frame_briefly_then_hides_and_ignores_late_frames(view):
    live(view)
    view.observe_rehearsal_preview(frame_event())
    view.observe_rehearsal_preview(frame_event(status='completed', color='red'))
    popup = view._rehearsal_preview
    assert popup.isVisible() and popup.finished
    assert popup.auto_hide.isActive() and popup.auto_hide.interval() == 1500
    assert popup.status.text() == 'Completed'
    assert popup.frame._source.toImage().pixelColor(0, 0).name() == '#ff0000'
    popup._hide_finished()
    view.observe_rehearsal_preview(frame_event())
    assert not popup.isVisible() and popup.frame is None and not popup.branches


def test_manual_close_dismisses_only_current_branch_and_minimize_is_respected(view):
    live(view)
    view.observe_rehearsal_preview(frame_event())
    popup = view._rehearsal_preview
    popup.close()
    view.observe_rehearsal_preview(frame_event(color='red'))
    assert 'branch-1' in popup.retired_ids and not popup.isVisible()
    view.observe_rehearsal_preview(frame_event(request='branch-2'))
    assert view._rehearsal_preview is popup and popup.isVisible() and popup.branch_id == 'branch-2'
    popup.showMinimized()
    view.observe_rehearsal_preview(frame_event(request='branch-2', color='red'))
    assert popup.isMinimized()


@pytest.mark.parametrize('blocked', ['no_run', 'disabled', 'no_fcm', 'wrong_run', 'competition'])
def test_preview_opens_only_for_enabled_current_live_local_trial(view, blocked):
    live(view)
    event = frame_event()
    if blocked == 'no_run':
        view.set_running(False)
    elif blocked == 'disabled':
        view.rehearsal_preview_enabled.setChecked(False)
    elif blocked == 'no_fcm':
        view.set_rehearsal_preview_preferences(fcm_enabled=False)
    elif blocked == 'wrong_run':
        event['run_id'] = 'old-run'
    else:
        view.observe({'type': 'started', 'run_id': 'run-1',
                      'config': {'research_rehearsal': True, 'competition_mode': True}})
    view.observe_rehearsal_preview(event)
    assert view._rehearsal_preview is None


def test_preview_can_show_from_main_view_when_trials_hidden_and_first_frame_is_final(view):
    live(view)
    view.hide()
    view.observe_rehearsal_preview(frame_event(status='completed'))
    popup = view._rehearsal_preview
    assert popup.isVisible() and popup.finished and popup.auto_hide.isActive()
    assert popup.frame._source.toImage().pixelColor(0, 0).name() == '#0000ff'


def test_late_frame_from_previous_episode_cannot_reopen_or_replace_current_branch(view):
    live(view)
    view.observe_rehearsal_preview(frame_event())
    popup = view._rehearsal_preview
    view.observe({'type': 'preparing', 'run_id': 'run-1', 'episode_id': 'episode-2'})
    assert not popup.isVisible()
    view.observe_rehearsal_preview(frame_event(status='completed', color='red'))
    assert not popup.isVisible()
    view.observe_rehearsal_preview(frame_event(request='branch-2', episode='episode-2', color='green'))
    assert popup.isVisible() and popup.branch_id == 'branch-2'
    view.observe_rehearsal_preview(frame_event(status='cancelled', color='red'))
    assert popup.branch_id == 'branch-2' and popup.frame._source.toImage().pixelColor(0, 0).name() == '#008000'


def test_saved_history_and_durable_keyframes_never_open_a_popup(view, tmp_path):
    view.set_rehearsal_preview_preferences(fcm_enabled=True)
    summary = tmp_path / 'summary.json'
    summary.write_text(json.dumps({'results': [], 'status': 'finished',
        'config': {'research_rehearsal': True, 'research_rehearsal_required': True}}), encoding='utf8')
    (tmp_path / 'events.jsonl').write_text(json.dumps({'type': 'rehearsal', 'status': 'running',
        'request_id': 'branch-old', 'question': 'Old branch.', 'keyframes': []}) + '\n', encoding='utf8')
    view.load_saved_run(summary)
    view.observe_rehearsal_preview(frame_event())
    view.observe({'type': 'rehearsal', 'status': 'running', 'keyframes': [frame_event()]})
    assert view._rehearsal_preview is None
    assert not view.rehearsal_panel.findChildren(TrialFrame)


def test_turning_preview_off_closes_window_without_changing_run_and_no_reopen_on_stop(view):
    live(view)
    config = view.configuration()
    view.observe_rehearsal_preview(frame_event())
    popup = view._rehearsal_preview
    view.rehearsal_preview_enabled.setChecked(False)
    assert not popup.isVisible() and view.configuration() == config and view._running
    view.rehearsal_preview_enabled.setChecked(True)
    view.observe_rehearsal_preview(frame_event())
    assert popup.isVisible()
    view.set_running(False)
    assert popup.finished and popup.auto_hide.isActive()
    popup._hide_finished()
    view.observe_rehearsal_preview(frame_event(request='late'))
    assert not popup.isVisible()


def test_concurrent_branches_have_independent_tabs_and_closing_one_keeps_the_other(view):
    live(view)
    view.observe_rehearsal_preview(frame_event(request='a', color='blue'))
    popup = view._rehearsal_preview
    view.observe_rehearsal_preview(frame_event(request='b', color='red'))
    assert popup.tabs.count() == len(popup.branches) == 2
    assert popup.summary.text() == '2 active' and popup.branch_id == 'a'
    assert popup.branches['a'].frame._source.toImage().pixelColor(0, 0).name() == '#0000ff'
    assert popup.branches['b'].frame._source.toImage().pixelColor(0, 0).name() == '#ff0000'
    popup.tabs.tabCloseRequested.emit(popup.tabs.indexOf(popup.branches['a']))
    assert popup.isVisible() and list(popup.branches) == ['b']
    view.observe_rehearsal_preview(frame_event(request='a', color='green'))
    assert list(popup.branches) == ['b'] and 'a' in popup.retired_ids
    view.observe_rehearsal_preview(frame_event(request='b', color='green'))
    assert popup.frame._source.toImage().pixelColor(0, 0).name() == '#008000'


def test_window_waits_for_all_branches_to_finish_before_final_dwell(view):
    live(view)
    for request in ('a', 'b'):
        view.observe_rehearsal_preview(frame_event(request=request))
    popup = view._rehearsal_preview
    view.observe_rehearsal_preview(frame_event(request='a', status='completed'))
    assert popup.isVisible() and not popup.finished and not popup.auto_hide.isActive()
    view.observe_rehearsal_preview(frame_event(request='b', status='handoff'))
    assert popup.finished and popup.auto_hide.isActive()
    popup._hide_finished()
    assert not popup.branches and popup.tabs.count() == 0 and popup.frame is None
    assert set(popup.retired_ids) == {'a', 'b'} and not popup.isVisible()


def test_dismissed_long_branch_stays_hidden_when_completed_history_rotates(view):
    live(view)
    view.observe_rehearsal_preview(frame_event(request='long'))
    popup = view._rehearsal_preview
    popup.tabs.tabCloseRequested.emit(0)
    for number in range(80):
        request = f'short-{number}'
        view.observe_rehearsal_preview(frame_event(request=request))
        view.observe_rehearsal_preview(frame_event(request=request, status='completed'))
    assert 'long' not in popup.retired_ids
    assert popup.dismissed_active_ids == {'long'}
    view.observe_rehearsal_preview(frame_event(request='long'))
    assert 'long' not in popup.branches
    assert len(popup.retired_ids) <= 64 and popup.tabs.count() <= 2
    view.observe_rehearsal_preview(frame_event(request='long', status='completed'))
    assert not popup.dismissed_active_ids and 'long' in popup.retired_ids


def test_preview_widgets_frames_and_retired_metadata_remain_bounded(view):
    live(view)
    view.set_rehearsal_preview_preferences(fcm_enabled=True, max_workers=8)
    for number in range(9):
        view.observe_rehearsal_preview(frame_event(request=f'branch-{number}'))
    popup = view._rehearsal_preview
    assert popup.tabs.count() == len(popup.branches) == 8
    assert 'branch-8' not in popup.branches
    assert len(popup.findChildren(TrialFrame)) == 8
    for number in range(100):
        oldest = next(iter(popup.branches))
        view.observe_rehearsal_preview(frame_event(request=oldest, status='completed'))
        view.observe_rehearsal_preview(frame_event(request=f'next-{number}'))
        assert popup.tabs.count() == len(popup.branches) == 8
        assert len(popup.findChildren(TrialFrame)) == 8
        assert len(popup.retired_ids) <= popup.RETIRED_IDS
    assert all('frame_png' not in vars(page) for page in popup.branches.values())
    popup.close()
    assert not popup.branches and popup.frame is None


@pytest.mark.parametrize('capacity', [0, 9, True, 2.5])
def test_preview_rejects_invalid_capacity_without_changing_preferences(view, capacity):
    with pytest.raises(ValueError, match='capacity'):
        view.set_rehearsal_preview_preferences(fcm_enabled=True, max_workers=capacity)
    assert view._rehearsal_preview_max_workers == 2
