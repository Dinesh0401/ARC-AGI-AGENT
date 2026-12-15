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


def test_sdk_nested_numpy_frames_are_snapshotted():
    import numpy as np
    from agents.frontier_agent import observation_key
    frame = [np.array([[1, 2], [3, 4]], dtype=np.int8)]
    result = normalize_observation({"frame": frame, "available_actions": [1], "levels_completed": np.int64(2)})
    assert result["frame"] == [[[1, 2], [3, 4]]]
    assert result["grid_shape"] == [2, 2]
    assert result["levels_completed"] == 2
    key = observation_key(result)
    frame[0][0, 0] = 9
    assert observation_key(result) == key


def test_sdk_rejects_invalid_click_coordinates_and_reset():
    from benchmark.sdk_evaluation import valid_sdk_action
    obs = normalize_observation({"frame": [[0]*5]*3, "available_actions": [0, 1, 6]})
    assert valid_sdk_action(("ACTION6", 4, 2), obs)
    assert valid_sdk_action("ACTION1", obs)
    for action in [("ACTION6", 5, 2), ("ACTION6", -1, 0), ("ACTION6", True, 0), ("ACTION6", 1.5, 0), (), ("ACTION1", 0, 0), "ACTION6", "RESET", None]:
        assert not valid_sdk_action(action, obs)


def test_sdk_metrics_separate_animation_and_final_frame_changes():
    class AnimatedEnv(FakeEnv):
        def reset(self):
            return {"frame":[[[0]],[[1]]],"available_actions":["ACTION1"],"status":"NOT_FINISHED"}
        def step(self,action,data=None):
            return {"frame":[[[2]],[[1]]],"available_actions":[],"status":"WIN"}
    result = run_sdk_game(FakeAgent(),AnimatedEnv(),lambda a:(a,None),3)
    assert result["unique_observations"] == 2
    assert result["unique_final_frames"] == 1
    assert result["final_frame_changed_steps"] == 0
