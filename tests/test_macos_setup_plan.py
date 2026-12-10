"""Hardware recommendations must not inherit Windows-only runtime assumptions."""
import unittest
from pandora.portable_setup import GIB, build_setup_plan, build_fresh_settings


class MacSetupPlanTests(unittest.TestCase):
    def hardware(self, ram=16, machine='arm64'):
        return dict(platform='Darwin', machine=machine, ram_bytes=ram * GIB,
                    cpu_logical_threads=8, cpu_physical_cores=8, gpus=[])

    def test_apple_profile_uses_native_metal_without_speech_or_cuda(self):
        plan = build_setup_plan(self.hardware())
        settings = build_fresh_settings(plan)
        self.assertFalse(settings['agent_cpu'])
        self.assertEqual(settings['reasoning_gpu_device'], 'auto')
        self.assertEqual(settings['agent_context'], 8192)
        self.assertEqual(settings['agent_qwen4_engine'], 'llama_cpp_qwen4')
        self.assertFalse(settings['speech_models_enabled'])
        self.assertEqual({row['id'] for row in plan['models'] if row['selected']},
                         {'qwen35-9b-q4', 'qwen35-9b-projector-f16'})
        self.assertEqual(plan['storage']['backend'], 'lima')
        self.assertTrue(plan['download_approval_required'])

    def test_intel_and_larger_apple_memory(self):
        self.assertTrue(build_setup_plan(self.hardware(machine='x86_64'))['settings']['agent_cpu'])
        self.assertEqual(build_setup_plan(self.hardware(32))['settings']['agent_context'], 32768)
        self.assertEqual(build_setup_plan(self.hardware(64))['settings']['agent_context'], 65536)

    def test_windows_profile_unchanged(self):
        hardware = self.hardware(64, 'AMD64') | {'platform': 'Windows', 'nvidia_driver': '580.10',
            'gpus': [{'total_mib': 12288, 'uuid': 'GPU-example', 'compute_capability': '8.6'}]}
        plan = build_setup_plan(hardware)
        self.assertEqual(plan['recommended_reasoner'], 'qwen4-35b-a3b-q4')
        self.assertEqual(plan['settings']['agent_qwen4_engine'], 'strata')
        self.assertEqual(plan['settings']['agent_context'], 65536)
        self.assertEqual(plan['storage']['backend'], 'wsl2')


if __name__ == '__main__':
    unittest.main()
