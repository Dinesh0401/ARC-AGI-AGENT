from types import SimpleNamespace
from memory.episodic import EpisodicMemory

def test_arrival_count_and_recent_key_agree():
    a = SimpleNamespace(objects={"a": SimpleNamespace(color=1, pixels=[(0, 0)])})
    b = SimpleNamespace(objects={"a": SimpleNamespace(color=1, pixels=[(0, 1)])})
    mem = EpisodicMemory()
    mem.add_experience(a, "ACTION1", 0, b)
    assert mem.get_visit_count(a) == 0
    assert mem.get_visit_count(b) == 1
    assert mem.get_recent_states() == [mem.state_key(b)]
