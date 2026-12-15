from learning.navigation_memory import train_navigation_memory, NavigationMemory
from environment.maze_task import MazeTask
from benchmark.navigation_benchmark import run_benchmark

def test_specialist_only_applies_to_declared_schema():
    memory = NavigationMemory(train_navigation_memory())
    assert memory.suggest({"game_id": "unknown"}) is None
    obs = MazeTask(99, walls=5).reset()
    assert memory.suggest(obs) in obs["available_actions"]

def test_enhanced_comparison_keeps_baseline_separate():
    report = run_benchmark(episodes=2, seed=100, walls=5, include_cognitive=True, include_enhanced=True)
    assert set(report["summary"]) == {"random", "shortest_path", "cognitive", "adaptive_cognitive", "navigation_specialist"}
