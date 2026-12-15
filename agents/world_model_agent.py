"""Predict the actual selected action with the shared learned model."""
from .multi_agent_system import BaseAgent, Blackboard
from world_model import PredictionEngine


class WorldModelAgent(BaseAgent):
    def __init__(self, blackboard: Blackboard, prediction_engine=None):
        super().__init__("WorldModelAgent", blackboard)
        self.prediction_engine = prediction_engine if prediction_engine is not None else PredictionEngine()
        self.blackboard.predictions["engine"] = self.prediction_engine

    def run(self) -> None:
        scene = self.blackboard.observations["current_scene"]
        action = self.blackboard.plans.get("selected_action")
        self.blackboard.predictions["predicted_state"] = None
        self.blackboard.predictions["predicted_action"] = None
        self.blackboard.predictions["confidence"] = None
        if scene is None or not isinstance(action, str) or action == "RESET":
            return
        prediction = self.prediction_engine.evaluate_action(scene, action)
        self.blackboard.predictions["predicted_state"] = prediction.predicted_state
        self.blackboard.predictions["predicted_action"] = action
        self.blackboard.predictions["confidence"] = prediction.confidence
        self.log_trace(action_type="Predict", reasoning=[f"Predicted selected action: {action}"],
                       confidence=prediction.confidence, metrics={"uncertainty": prediction.uncertainty})
