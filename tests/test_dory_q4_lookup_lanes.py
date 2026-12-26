"""Combined proposals remain bounded and only verified tokens enter lookup history."""
from unittest.mock import Mock

import pytest

from tools.dory_strata.q4_lanes import LaneProposals, LookupLaneProposals


@pytest.mark.parametrize('count', [True, 0, 5, 2.5])
def test_lookup_batch_rejects_invalid_counts(count):
    with pytest.raises(ValueError, match='lookup batch'):
        LookupLaneProposals([], 4, 16, count)


@pytest.mark.parametrize('rows,extra,active,expected', [
    ([[1, 2], [3, 4], [5, 6]], [7, 8], 2, [[1, 2], [7, 8]]),
    ([[1, 2]], [3, 4], 4, [[1, 2], [3, 4]]),
    ([[1, 2]], [1, 2], 4, [[1, 2]]),
    ([[1, 2, 3, 4, 5]], [6, 7], 4, [[1, 2, 3, 4, 5]]),
    ([], [1, 2], 4, [[1, 2]]),
    ([], [], 4, []),
])
def test_combined_lookup_respects_active_budget_without_padding(monkeypatch, rows, extra, active, expected):
    monkeypatch.setattr(LaneProposals, 'candidates', lambda self, count: rows)
    proposals = LookupLaneProposals([], 4, 16, 4)
    proposals.lookup.propose = Mock(return_value=extra)
    assert proposals.candidates(16, active) == expected
    proposals.lookup.propose.assert_called_once_with(4)


def test_refinement_does_not_enter_completed_lookup_history():
    prompt = list(range(16))
    proposals = LookupLaneProposals(prompt, 4, 16, 3)
    proposals.refine([[20, 21, 22]], [[30, 31, 32]])
    assert proposals.lookup.tokens == prompt
    assert proposals.history == prompt
    proposals.append(40)
    assert proposals.lookup.tokens == proposals.history == prompt + [40]
