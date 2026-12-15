"""Competition-oriented wrapper; local profiling, not official certification."""
import time
from typing import Dict, Any, List
from agents.cognitive_agent import CognitiveAgent
from optimization.competition_config import CompetitionConfig, ExecutionMode
from optimization.memory_optimizer import MemoryOptimizer
from optimization.profiler import RuntimeProfiler


class CompetitionCognitiveAgent(CognitiveAgent):
    def __init__(self, name: str = "CompetitionCognitiveAgent", seed: int = 42):
        super().__init__(name=name, seed=seed, trace_file=None)
        self.config = CompetitionConfig(mode=ExecutionMode.COMPETITION)
        self.memory_optimizer = MemoryOptimizer()
        self.profiler = RuntimeProfiler()

    def choose_action(self, frames: List[Dict[str, Any]], latest_frame: Dict[str, Any]) -> Any:
        start = time.perf_counter()
        self.memory_optimizer.prune_memory(self.memory)
        self.profiler.record_latency("memory", (time.perf_counter() - start) * 1000)
        action = super().choose_action(frames, latest_frame)
        self.profiler.record_latency("total_act", (time.perf_counter() - start) * 1000)
        return action
