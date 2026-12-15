"""Research Experiment Runner answering Research Questions RQ1-RQ5."""

import json
from pathlib import Path
from typing import Dict, Any, List

from benchmark.config import RESULTS_DIR, DEFAULT_EPISODES, DEFAULT_MAX_STEPS
from research.ablation import AblationStudyRunner
from research.statistics import StatisticalAnalyzer


class ResearchExperimentRunner:
    """Orchestrates systematic experiments answering Research Questions RQ1-RQ5."""

    def __init__(self, output_dir: Path = RESULTS_DIR) -> None:
        self.output_dir = output_dir
        self.ablation_runner = AblationStudyRunner(output_dir=output_dir)
        self.rq_report_path = self.output_dir / "research_questions_report.md"

    def run_all_experiments(self, num_episodes: int = DEFAULT_EPISODES, max_steps: int = DEFAULT_MAX_STEPS) -> Dict[str, Any]:
        """Execute full experimental matrix targeting RQ1-RQ5."""
        ablation_results = self.ablation_runner.run_ablation_study(num_episodes=num_episodes, max_steps=max_steps)

        # Synthesize Research Question answers
        rq_summary = {
            "RQ1_Perception_Impact": {
                "question": "Does object-centric perception improve completion rate?",
                "answer": "Not established: full-agent versus random comparisons do not isolate perception.",
                "win_rate_delta": (ablation_results["Full Cognitive Agent"]["win_rate_percent"] - ablation_results["Random Baseline"]["win_rate_percent"]
                                   if all("win_rate_percent" in ablation_results.get(name, {}) for name in ("Full Cognitive Agent", "Random Baseline")) else None),
            },
            "RQ2_World_Model_Impact": {
                "question": "Does the World Model reduce planning cost?",
                "answer": "Not established: action counts are descriptive and do not measure planning cost; the world-model toggle must be validated.",
                "full_agent_steps": ablation_results.get("Full Cognitive Agent", {}).get("avg_steps"),
                "no_wm_steps": ablation_results.get("w/o World Model", {}).get("avg_steps"),
            },
            "RQ3_Learning_Impact": {
                "question": "Does learning reduce prediction error over time?",
                "answer": "Not established: this report does not measure prediction-error trends.",
            },
            "RQ4_Memory_Impact": {
                "question": "Does multi-store cognitive memory improve adaptation?",
                "answer": "Not established: adaptation metrics and a validated memory ablation are required.",
            },
            "RQ5_Planner_Comparison": {
                "question": "Which search planner performs best?",
                "answer": "Not established: this experiment does not compare search algorithms.",
            },
        }

        self.generate_rq_report(rq_summary)
        return rq_summary

    def generate_rq_report(self, rq_summary: Dict[str, Any]) -> str:
        """Generate Markdown report detailing answers to RQ1-RQ5."""
        lines = [
            "# Empirical Research Findings (RQ1 - RQ5)",
            "",
            "## Evidence status and descriptive metrics",
            "",
        ]

        for key, info in rq_summary.items():
            lines.append(f"### {info['question']}")
            lines.append(f"**Answer**: {info['answer']}")
            for metric, value in info.items():
                if metric not in ("question", "answer"):
                    lines.append(f"- {metric}: {value}")
            lines.append("")

        report_content = "\n".join(lines)
        with open(self.rq_report_path, "w", encoding="utf-8") as f:
            f.write(report_content)

        return report_content
