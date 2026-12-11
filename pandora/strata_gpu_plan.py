"""Explicit primary/helper placement for the pinned Qwen4 Strata runtime.

Helper caches are experimental. No layer splitting, lossy routing or automatic
model substitutions are enabled. The verified profile ranks primary experts.
"""
from pathlib import Path

from .gpu_devices import GPUSelectionError, gpu_inventory, memory_snapshot, resolve_gpu, validate_selector


DEFAULT_HELPER_MIB = 3072
HELPER_RESERVE_MIB = 1024


def resolve_helper(selector, primary):
    """Auto can use a spare card; an explicit missing/same card is an error."""
    validate_selector(selector)
    if selector == 'cpu':  # Disabled, using the existing device-selector format.
        return None
    if selector == 'auto':
        candidates = [g for g in gpu_inventory() if g['uuid'].lower() != primary.lower()]
        return max(candidates, key=lambda g: g['total_mib'])['uuid'] if candidates else None
    device = resolve_gpu(selector)
    if device['uuid'].lower() == primary.lower():
        raise GPUSelectionError('The Strata expert helper must be a different GPU from reasoning.')
    return device['uuid']


def helper_plan(primary, helper, budget_mib, derived, *, vision_reserve_mib=0):
    """Bound native expert slots by real dedicated VRAM, not a WDDM budget.

Use the largest aligned expert in the verified pack, conservatively allowing
for heterogeneous layers and keeping space for display, CUDA and scratch.
"""
    if type(budget_mib) is not int or not 256 <= budget_mib <= 131072:
        raise ValueError('Helper cache must be between 256 and 131072 MiB.')
    helper = resolve_helper(helper, primary)
    if helper is None:
        return {'primary': primary, 'helper': None, 'helper_slots': 0}
    sizes = []
    for line in (Path(derived) / 'pack/native_experts.txt').read_text(encoding='utf8').splitlines():
        if line.strip() and not line.lstrip().startswith('#'):
            fields = line.split()
            if len(fields) < 8:
                raise ValueError('Invalid verified native expert inventory.')
            size = int(fields[4])
            if size <= 0:
                raise ValueError('Invalid native expert byte size.')
            sizes.append((size + 255) // 256 * 256)
    if not sizes:
        raise ValueError('Missing native expert byte sizes.')
    free = memory_snapshot(helper)['free']
    reserve = HELPER_RESERVE_MIB + vision_reserve_mib
    available = min(budget_mib * 1024**2, free - reserve * 1024**2)
    slots = min(8000, max(0, available // max(sizes)))
    if slots < 1:
        raise GPUSelectionError('The Strata helper has insufficient free VRAM. Free its memory or disable the expert helper.')
    return {'primary': primary, 'helper': helper, 'helper_slots': slots,
            'helper_budget_mib': budget_mib, 'helper_free_bytes_at_load': free,
            'helper_reserved_mib': reserve, 'helper_slot_bytes': max(sizes),
            'experimental': True, 'remote_expert_opt': True}
