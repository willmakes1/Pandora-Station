"""Keep test activity out of the operator's profile and diagnostics."""
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest


def pytest_configure(config):
    """Choose a disposable profile before collection, including for child processes."""
    from pandora.agent_profiles import ProfileStore

    temp = TemporaryDirectory(prefix='pandora-pytest-')
    config.add_cleanup(temp.cleanup)
    home = Path(temp.name).resolve()
    env = pytest.MonkeyPatch()
    config.add_cleanup(env.undo)
    env.setenv('PANDORA_STATION_HOME', str(home))
    env.delenv('PANDORA_AGENT_PROFILE', raising=False)
    # A checkout containing user_data would otherwise select the legacy profile.
    # Use a temporary installation selection so tests can select other profiles.
    ProfileStore(home=home).select_next('default')


@pytest.fixture(autouse=True)
def isolated_operational_diagnostics(monkeypatch, tmp_path):
    # persist_generation passes its own directory to record_generation. Redirect
    # both paths, including tool calls made without an active task/controller.
    folder = tmp_path / 'generation-diagnostics'
    monkeypatch.setattr('pandora.generation_diagnostics.FAILURE_DIRECTORY', folder)
    monkeypatch.setattr('pandora.generation_metrics.DIRECTORY', folder)
    monkeypatch.setattr('pandora.performance_timeline.DIRECTORY', folder)


@pytest.fixture(autouse=True)
def view_sets_started_in_this_process(monkeypatch):
    """Saved view sets carry any timestamp in tests; only the restart tests move the launch time."""
    from pandora import design_subject
    monkeypatch.setattr(design_subject, 'PROCESS_STARTED', 0)


@pytest.fixture(autouse=True)
def multiview_mesh_weights_absent(monkeypatch):
    """Part steps and the mesh model choice never depend on whether the 4.9 GB Hunyuan3D-2mv weights are
    downloaded on this machine; tests that need the model ready patch mv_readiness or mesh_model."""
    from pandora import hunyuan3d_contract
    monkeypatch.setattr(hunyuan3d_contract, 'MV_ROOT', hunyuan3d_contract.MV_ROOT / 'absent-in-tests')
