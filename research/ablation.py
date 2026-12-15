"""Ablation study suite measuring individual contribution of Cognitive Memory, World Model, Planning, and Learning."""

import json
from pathlib import Path
from typing import Dict, Any, List

from agents.random_agent import RandomAgent
from agents.cognitive_agent import CognitiveAgent
from environment.wrapper import ARCEnvironment
from benchmark.benchmark_runner import BenchmarkRunner
from benchmark.config import RESULTS_DIR, DEFAULT_EPISODES, DEFAULT_MAX_STEPS
from research.statistics import StatisticalAnalyzer


class AblationStudyRunner:
    """Executes ablation experiments turning off cognitive modules one by one."""

    def __init__(self, output_dir: Path = RESULTS_DIR) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.ablation_report_path = self.output_dir / "ablation_report.md"

    def run_ablation_study(
        self, num_episodes: int = DEFAULT_EPISODES, max_steps: int = DEFAULT_MAX_STEPS, game_id: str = "sample_game"
    ) -> Dict[str, Dict[str, Any]]:
        """Run all 6 ablation configurations."""
        env = ARCEnvironment(game_id=game_id)
        results: Dict[str, Dict[str, Any]] = {}

        # 1. Random Baseline
        random_agent = RandomAgent(name="Random Baseline")
        res_random = BenchmarkRunner(agent=random_agent, env=env).run_benchmark(num_episodes=num_episodes, max_steps=max_steps)
        results["Random Baseline"] = res_random

        # 2. Full Cognitive Agent
        full_agent = CognitiveAgent(name="Full Cognitive Agent")
        res_full = BenchmarkRunner(agent=full_agent, env=env).run_benchmark(num_episodes=num_episodes, max_steps=max_steps)
        results["Full Cognitive Agent"] = res_full

        # 3. w/o Memory
        no_mem_agent = CognitiveAgent(name="w/o Memory", enable_memory=False)
        res_no_mem = BenchmarkRunner(agent=no_mem_agent, env=env).run_benchmark(num_episodes=num_episodes, max_steps=max_steps)
        results["w/o Memory"] = res_no_mem

        # 4. w/o World Model
        no_wm_agent = CognitiveAgent(name="w/o World Model", enable_world_model=False)
        res_no_wm = BenchmarkRunner(agent=no_wm_agent, env=env).run_benchmark(num_episodes=num_episodes, max_steps=max_steps)
        results["w/o World Model"] = res_no_wm

        # 5. w/o Planning
        no_plan_agent = CognitiveAgent(name="w/o Planning", enable_planning=False)
        res_no_plan = BenchmarkRunner(agent=no_plan_agent, env=env).run_benchmark(num_episodes=num_episodes, max_steps=max_steps)
        results["w/o Planning"] = res_no_plan

        # 6. w/o Learning
        no_learn_agent = CognitiveAgent(name="w/o Learning", enable_learning=False)
        res_no_learn = BenchmarkRunner(agent=no_learn_agent, env=env).run_benchmark(num_episodes=num_episodes, max_steps=max_steps)
        results["w/o Learning"] = res_no_learn

        self.generate_ablation_report(results)
        return results

    def generate_ablation_report(self, results: Dict[str, Dict[str, Any]]) -> str:
        """Generate Markdown ablation report with statistical confidence intervals."""
        lines = [
            "# ARC-AGI-3 Cognitive Agent Ablation Study",
            "",
            "## Observed Configuration Metrics",
            "",
            "| Variant Configuration | Win Rate (%) | Avg Steps | Avg Efficiency | Approx. 95% CI half-width (steps) | Delta vs Baseline |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]

        baseline_win = results.get("Random Baseline", {}).get("win_rate_percent")

        for variant, metrics in results.items():
            win_rate = metrics.get("win_rate_percent", 0.0)
            avg_steps = metrics.get("avg_steps", 0.0)
            avg_eff = metrics.get("avg_efficiency", 0.0)

            # Compute stats on steps across episodes
            ep_steps = [ep.get("total_steps", 0) for ep in metrics.get("episodes", [])]
            stats = StatisticalAnalyzer.calculate_stats(ep_steps)

            delta_str = (f"{win_rate - baseline_win:+.1f} pp"
                         if baseline_win is not None and "win_rate_percent" in metrics else "N/A")

            lines.append(
                f"| **{variant}** | {win_rate:.1f}% | {avg_steps:.2f} | {avg_eff:.4f} | ±{stats['ci_95']:.2f} | {delta_str} |"
            )

        lines.extend(
            [
                "",
                "## Findings & Module Impact",
                "",
                "- Configuration differences are descriptive, not evidence of individual module effects.",
                "- Module toggles are implemented, but the world-model condition also disables model-based planning and learning; memory retains current-observation state. Verify interventions and matched task seeds before attributing effects.",
                "- The current sample environment has no winning condition; its win rates cannot measure task completion ability.",
                "",
                "---",
                "*Report generated by ARC-AGI-3 Research Ablation Suite.*",
            ]
        )

        report = "\n".join(lines)
        with open(self.ablation_report_path, "w", encoding="utf-8") as f:
            f.write(report)

        return report
