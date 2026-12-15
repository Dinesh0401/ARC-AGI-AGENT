from benchmark.sdk_evaluation import normalize_observation, run_sdk_game
from types import SimpleNamespace

class FakeAgent:
    def on_episode_start(self): pass
    def on_episode_end(self): pass
    def choose_action(self, frames, obs): return "ACTION1"
    def record_step(self, *args, **kwargs): pass

class FakeEnv:
    def reset(self):
        return {"frame": [[1]], "available_actions": ["ACTION1"], "status": "NOT_FINISHED"}
    def step(self, action, data=None):
        return {"frame": [[2]], "available_actions": [], "status": "WIN"}

def test_sdk_protocol_counts_terminal_step():
    result = run_sdk_game(FakeAgent(), FakeEnv(), lambda a: (a, None), 3)
    assert result["steps"] == 1
    assert result["sdk_win"] is True

def test_normalizes_enum_like_actions():
    obs = SimpleNamespace(frame=[[1]], available_actions=[SimpleNamespace(name="ACTION1")],
                          state=SimpleNamespace(name="WIN"))
    assert normalize_observation(obs)["available_actions"] == ["ACTION1"]
    assert normalize_observation(obs)["status"] == "WIN"


def test_numeric_sdk_action_ids_are_normalized():
    obs = {"frame": [[1]], "available_actions": [0, 1, 2, "3", 6, 7]}
    assert normalize_observation(obs)["available_actions"] == ["RESET", "ACTION1", "ACTION2", "ACTION3", "ACTION6", "ACTION7"]


def test_sdk_reports_measured_coverage():
    result = run_sdk_game(FakeAgent(), FakeEnv(), lambda a: (a, None), 3)
    assert result["unique_observations"] == 2
    assert result["changed_steps"] == 1
    assert result["transitions"][0]["new_state"] is True
