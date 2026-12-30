"""First-run proposals must never replace an owner's saved configuration."""
import json

from pandora import config, portable_setup
from pandora.creator_mission import DEFAULT_CREATOR_MISSION, creator_mission


def test_new_install_uses_hardware_profile_without_writes(monkeypatch, tmp_path):
    monkeypatch.setattr(config, 'DATA', tmp_path)
    calls = []
    def inventory(root):
        calls.append(root)
        return {'cpu_logical_threads': 8, 'cpu_physical_cores': 4,
                'ram_bytes': 16 * portable_setup.GIB, 'gpus': []}
    monkeypatch.setattr(portable_setup, 'detect_hardware', inventory)
    settings = config.load_settings()
    assert len(calls) == 1
    assert not (tmp_path / 'settings.json').exists()
    assert settings['memory_buffer_pool_mib'] == 1024
    assert settings['agent_native_threads'] == 4
    assert settings['agent_provider'] == 'ollama'
    assert not settings['agent_cpu']  # Auto lets the service discover non-NVIDIA GPUs too.
    assert settings['agent_context'] == 8192
    assert settings['user_title'] == 'User'
    assert not settings['owner_email_enabled'] and not settings['speech_models_enabled']
    assert 'bitcoin_address' not in settings['creator_mission']
    assert settings['agent_temperature'] == 1.0
    assert not settings['autonomous_decisions'] and not settings['reflection_enabled']
    assert settings['conversation_tools_enabled'] and settings['memory_context_enabled']
    assert settings['sampling_revision'] == 1


def test_new_windows_gpu_install_keeps_controller_and_web_disabled(monkeypatch, tmp_path):
    monkeypatch.setattr(config, 'DATA', tmp_path)
    monkeypatch.setattr(portable_setup, 'detect_hardware', lambda root: {
        'platform': 'Windows', 'architecture': 'AMD64',
        'cpu_logical_threads': 16, 'cpu_physical_cores': 8,
        'ram_bytes': 64 * portable_setup.GIB,
        'gpus': [{'total_mib': 12288, 'uuid': 'gpu-fixture'}]})
    settings = config.load_settings()
    assert settings['agent_provider'] == 'llama_cached'
    assert settings['agent_fcm_enabled'] is False
    assert settings['agent_web_access_enabled'] is False
    assert settings['agent_web_interaction_enabled'] is False
    assert settings['agent_web_allow_all_domains'] is False
    assert settings['agent_web_allowed_sites'] == []
    assert not (tmp_path / 'settings.json').exists()


def test_saved_install_does_not_probe_or_recommend(monkeypatch, tmp_path):
    monkeypatch.setattr(config, 'DATA', tmp_path)
    monkeypatch.setattr(portable_setup, 'detect_hardware',
                        lambda *args: (_ for _ in ()).throw(AssertionError('Existing owner was probed')))
    saved = {'user_title': 'Owner', 'speech_models_enabled': True, 'owner_email_enabled': True,
             'agent_fcm_enabled': True,
             'memory_buffer_pool_mib': 16384, 'agent_model': 'cached-owner-model',
             'agent_temperature': 0.7, 'sampling_revision': 1,
             'autonomous_decisions': True, 'reflection_enabled': True,
             'system_prompt_override_enabled': True, 'system_prompt_override': 'My custom assistant instructions.',
             'creator_mission': {'objective': 'Build useful local tools.',
                                 'bitcoin_address': 'legacy-saved-value', 'address_source': 'Saved setting'}}
    path = tmp_path / 'settings.json'
    path.write_text(json.dumps(saved), encoding='utf-8')
    before = path.read_bytes()
    settings = config.load_settings()
    assert all(settings[key] == value for key, value in saved.items())
    assert path.read_bytes() == before
    mission = creator_mission(settings)
    # Historical data stays on disk, but removed commercial fields must not
    # re-enter the generated runtime mission or clean-install defaults.
    assert mission['objective'] == 'Build useful local tools.'
    assert 'bitcoin_address' not in mission and 'address_source' not in mission
    assert 'bitcoin_address' not in DEFAULT_CREATOR_MISSION


def test_existing_legacy_sampling_migration_remains(monkeypatch, tmp_path):
    monkeypatch.setattr(config, 'DATA', tmp_path)
    (tmp_path / 'settings.json').write_text('{}', encoding='utf-8')
    settings = config.load_settings()
    assert settings['agent_temperature'] == 0.95
    assert settings['sampling_revision'] == 1
