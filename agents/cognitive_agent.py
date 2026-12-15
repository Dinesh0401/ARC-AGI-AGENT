"""Cognitive Agent integrating Perception, Memory, Reasoning, World Model, Planning, and Learning via Multi-Agent System."""

import random
from typing import Any, Dict, List, Optional
from agents.base import BaseAgent as BaseAgentInterface
from agents.multi_agent_system import Blackboard, TraceLog
from agents.goal_agent import GoalAgent
from agents.world_model_agent import WorldModelAgent
from agents.perception_agent import PerceptionAgent
from agents.memory_agent import MemoryAgent
from agents.hypothesis_agent import HypothesisAgent
from agents.critic_agent import CriticAgent
from agents.planner_agent import PlannerAgent
from agents.executor_agent import ExecutorAgent
from analysis.calibration import CalibrationMonitor
from learning.navigation_memory import NavigationMemory
from agents.frontier_agent import FrontierAgent

class CognitiveAgent(BaseAgentInterface):
    """Full Cognitive Architecture Agent implemented as a True Blackboard System."""

    def __init__(
        self,
        name: str = "CognitiveAgent",
        seed: int = 42,
        enable_memory: bool = True,
        enable_world_model: bool = True,
        enable_planning: bool = True,
        enable_learning: bool = True,
        trace_file: Optional[str] = "trace.json",
        adaptive_planning: bool = False,
        navigation_prior=None,
    ) -> None:
        super().__init__(name=name)
        self.seed = seed
        self.adaptive_planning = adaptive_planning
        self.navigation_prior = navigation_prior
        self.enable_memory = enable_memory
        self.enable_world_model = enable_world_model
        self.enable_planning = enable_planning
        self.enable_learning = enable_learning
        self._rng = random.Random(seed)

        # Multi-Agent Orchestrator Setup
        self.trace_log = TraceLog(trace_file=trace_file)
        self._initialize_pipeline()

    def _initialize_pipeline(self) -> None:
        self.blackboard = Blackboard(self.trace_log)
        self.calibration = CalibrationMonitor()
        self.click_explorer = FrontierAgent(seed=self.seed, object_clicks=True)
        self.navigation_memory = NavigationMemory(self.navigation_prior) if self.navigation_prior is not None else None
        
        self.perception_agent = PerceptionAgent(self.blackboard)
        self.memory_agent = MemoryAgent(self.blackboard)
        self.goal_agent = GoalAgent(self.blackboard)
        self.hypothesis_agent = HypothesisAgent(self.blackboard)
        self.world_model_agent = WorldModelAgent(self.blackboard, self.hypothesis_agent.prediction_engine)
        self.critic_agent = CriticAgent(self.blackboard)
        self.planner_agent = PlannerAgent(self.blackboard, self.hypothesis_agent, self.memory_agent, seed=self.seed, adaptive=self.adaptive_planning)
        self.executor_agent = ExecutorAgent(self.blackboard)
        self.prediction_engine = self.hypothesis_agent.prediction_engine
        self.hypothesis_engine = self.hypothesis_agent.engine

    def reset(self) -> None:
        """Reset internal agent memory & state between episodes."""
        super().reset()
        self._rng = random.Random(self.seed)
        self._initialize_pipeline()

    @property
    def memory(self):
        """Expose current pipeline memory to legacy evaluation consumers."""
        return self.memory_agent.memory

    def is_done(self, frames: List[Dict[str, Any]], latest_frame: Dict[str, Any]) -> bool:
        """Check if the goal is achieved or if we should terminate."""
        if latest_frame.get("done") or latest_frame.get("status") in ("WIN", "GAME_OVER"):
            return True
        solved = self.memory.knowledge_base.facts.get("solved", False)
        return solved.get("value") is True if isinstance(solved, dict) else solved is True

    def choose_action(self, frames: List[Dict[str, Any]], latest_frame: Dict[str, Any], human_action: Optional[str] = None) -> Any:
        """Execute Multi-Agent Pipeline via True Blackboard Architecture."""
        self.blackboard.current_step += 1
        
        # Inject raw frame into blackboard
        self.blackboard.observations["latest_frame"] = latest_frame
        
        # Sequential Agent Execution
        self.perception_agent.run()
        if self.navigation_memory is not None and self.enable_learning:
            self.navigation_memory.observe(latest_frame)
        previous_scene = self.blackboard.observations.get('last_scene')
        previous_action = self.blackboard.plans.get('selected_action')
        current_scene = self.blackboard.observations.get('current_scene')
        predicted = self.blackboard.predictions.get("predicted_state")
        confidence = self.blackboard.predictions.get("confidence")
        if (predicted is not None and current_scene is not None and confidence is not None
                and previous_action == self.blackboard.predictions.get("predicted_action")):
            correct = self.memory.episodic.state_key(predicted) == self.memory.episodic.state_key(current_scene)
            self.calibration.observe(confidence, correct)
            self.blackboard.metrics["prediction_calibration"] = self.calibration.summary()
        if (self.adaptive_planning and self.enable_memory and previous_scene is not None
                and current_scene is not None and self.planner_agent.last_strategy is not None):
            # Novelty is an observable proxy, not evidence of reaching the task goal.
            novel = self.memory.episodic.get_visit_count(current_scene) == 0
            changed = self.memory.episodic.state_key(previous_scene) != self.memory.episodic.state_key(current_scene)
            self.planner_agent.strategy.observe(self.planner_agent.last_strategy, float(novel and changed))
            self.planner_agent.last_strategy = None
        if self.enable_memory and previous_scene is not None and current_scene is not None and previous_action is not None:
            reward = self.history.records[-1].reward if self.history.records else 0.0
            self.memory.episodic.add_experience(previous_scene, previous_action, reward, current_scene)
        if not self.enable_memory:
            # Keep only current-observation memory required by downstream interfaces.
            self.memory_agent.reset()
            self.planner_agent.state_history.clear()
            self.planner_agent.recent_actions.clear()
            self.planner_agent.active_plan = None
            self.blackboard.plans['banned_actions'].clear()
        self.memory_agent.run()
        self.blackboard.hypotheses['engine'] = self.hypothesis_agent.engine
        self.goal_agent.run()
        if self.enable_world_model and self.enable_learning:
            self.hypothesis_agent.run()
            self.critic_agent.run()
        
        specialist_action = (self.navigation_memory.suggest(latest_frame)
                             if self.navigation_memory is not None and self.enable_memory
                             and self.enable_world_model and self.enable_planning else None)
        if human_action:
            self.planner_agent.last_strategy = None
            self.blackboard.plans["selected_action"] = human_action
            self.trace_log.log(
                "HumanController", self.blackboard.current_step, "Override",
                [f"Human manually executed {human_action}."]
            )
            game_action = self.executor_agent.run()
        elif specialist_action is not None:
            self.planner_agent.last_strategy = None
            self.blackboard.plans['selected_action'] = specialist_action
            self.blackboard.plans['active_plan'] = None
            self.trace_log.log('NavigationMemory', self.blackboard.current_step, 'SpecialistPlan',
                               ['BFS using observed action displacements and synthetic marker schema.'])
            game_action = self.executor_agent.run()
        else:
            if not self.enable_world_model:
                # All current planning/exploration implementations query a model.
                valid = [x for x in latest_frame.get('available_actions', [])
                         if isinstance(x, str) and x != 'RESET']
                self.blackboard.plans['selected_action'] = self._rng.choice(valid) if valid else None
                self.blackboard.plans['active_plan'] = None
            else:
                self.planner_agent.run(enable_search=self.enable_planning)
            game_action = self.executor_agent.run()
        
        # Resolve unparameterized click proposals before recording the prediction.
        # ACTION6 is a coordinate action, not a synonym for ACTION1.
        selected = self.blackboard.plans.get("selected_action")
        if selected == "ACTION6":
            click_obs = dict(latest_frame, available_actions=["ACTION6"])
            proposal = self.click_explorer.choose_action(frames, click_obs)
            if proposal is not None:
                _, x, y = proposal
                self.blackboard.plans["selected_action"] = f"ACTION6({x},{y})"
                self.blackboard.plans["active_plan"] = None
                game_action = self.executor_agent.run()
        if self.enable_world_model:
            self.world_model_agent.run()

        if self.navigation_memory is not None:
            self.navigation_memory.remember(latest_frame, game_action)

        # Advance State
        self.blackboard.observations["last_scene"] = self.blackboard.observations["current_scene"]
        
        # Keep metrics matching old interface so main.py doesn't crash if it looks for them
        self.prediction_engine = self.hypothesis_agent.prediction_engine
        self.hypothesis_engine = self.hypothesis_agent.engine
        
        return game_action
