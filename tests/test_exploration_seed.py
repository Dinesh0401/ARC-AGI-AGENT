from types import SimpleNamespace
import numpy as np
from learning.exploration import CuriosityExplorer


def test_explorer_uses_local_seed():
    class Memory:
        def get_visit_count(self, state):
            return 0
    class Model:
        def evaluate_action(self, state, action):
            return SimpleNamespace(predicted_state=state)
    state = SimpleNamespace(objects={})
    before = np.random.get_state()
    a = CuriosityExplorer(Memory(), Model(), seed=21)
    b = CuriosityExplorer(Memory(), Model(), seed=21)
    for _ in range(20):
        assert a.choose_action(state, ["ACTION1", "ACTION2"]) == b.choose_action(state, ["ACTION1", "ACTION2"])
    after = np.random.get_state()
    assert np.array_equal(before[1], after[1])
    assert before[2:] == after[2:]
