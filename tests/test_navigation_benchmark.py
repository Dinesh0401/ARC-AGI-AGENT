import pytest

from environment.navigation_task import NavigationTask
from benchmark.navigation_benchmark import run_benchmark, shortest_path_action, wilson_interval


def test_seeded_reset_and_observation_isolation():
    task = NavigationTask(7)
    expected = task.reset()
    task.step("ACTION1")
    assert task.reset() == expected
    expected["frame"][0][0] = 99
    assert task.reset()["frame"][0][0] != 99


@pytest.mark.parametrize("seed", range(20))
def test_shortest_path_reaches_goal_optimally(seed):
    task = NavigationTask(seed)
    obs = task.reset()
    while not obs["done"]:
        obs, reward, done, info = task.step(shortest_path_action(obs))
    assert reward == 1 and done and info["status"] == "WIN"
    assert task.current_step == task.optimal_steps
    with pytest.raises(RuntimeError):
        task.step("ACTION1")


def test_invalid_actions_consume_budget():
    task = NavigationTask(5, max_steps=2)
    assert task.step("RESET")[2] is False
    obs, reward, done, info = task.step(("ACTION6", 1, 1))
    assert done and reward == 0 and obs["status"] == "GAME_OVER"
    assert info["invalid_actions"] == 2


def test_seed_matched_reproducible_benchmark():
    result = run_benchmark(25, 8)
    assert result == run_benchmark(25, 8)
    assert result["official_arc_score"] is False
    assert result["summary"]["shortest_path"]["wins"] == 25
    assert result["summary"]["shortest_path"]["mean_efficiency"] == 1
    for first, second in zip(result["episodes"][::2], result["episodes"][1::2]):
        assert first["seed"] == second["seed"]
        assert first["optimal_steps"] == second["optimal_steps"]


def test_wilson_interval_and_invalid_configuration():
    assert wilson_interval(0, 10)[0] == pytest.approx(0)
    assert wilson_interval(10, 10)[1] == pytest.approx(1)
    assert wilson_interval(0, 10)[1] > 0
    with pytest.raises(ValueError):
        run_benchmark(0)
    with pytest.raises(ValueError):
        run_benchmark(max_steps=2)


def test_cognitive_navigation_smoke(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = run_benchmark(episodes=1, size=2, max_steps=2, include_cognitive=True)
    assert result["summary"]["cognitive"]["episodes"] == 1
    assert not (tmp_path / "trace.json").exists()
    assert all(row["steps"] <= 2 for row in result["episodes"])
