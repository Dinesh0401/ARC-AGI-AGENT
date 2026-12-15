import pytest
from environment.maze_task import MazeTask, maze_oracle
from benchmark.navigation_benchmark import run_benchmark

@pytest.mark.parametrize("seed", range(15))
def test_oracle_solves_generated_maze(seed):
    env = MazeTask(seed, walls=7)
    obs = env.reset()
    assert obs == MazeTask(seed, walls=7).reset()
    while not obs["done"]:
        obs, _, _, _ = env.step(maze_oracle(obs))
    assert env.status == "WIN"
    assert env.current_step == env.optimal_steps

def test_maze_control_benchmark():
    result = run_benchmark(episodes=5, walls=5)
    assert result["summary"]["shortest_path"]["wins"] == 5
    assert result["task"] == "synthetic_maze_v1"
