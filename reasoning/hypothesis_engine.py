from enum import Enum, auto
from typing import List, Dict, Set, Optional
from dataclasses import dataclass, field

class HypothesisStatus(Enum):
    ACTIVE = auto()
    REJECTED = auto()
    VERIFIED = auto()

@dataclass
class Hypothesis:
    """A testable assumption about the environment."""
    id: str
    description: str
    target_object_id: Optional[str] = None
    action: Optional[str] = None
    expected_effect: Optional[str] = None
    
    confidence: float = 0.5
    status: HypothesisStatus = HypothesisStatus.ACTIVE
    
    supporting_observations: List[str] = field(default_factory=list)
    contradicting_observations: List[str] = field(default_factory=list)
    
    def _refresh_status(self):
        if self.confidence > 0.9:
            self.status = HypothesisStatus.VERIFIED
        elif self.confidence < 0.2:
            self.status = HypothesisStatus.REJECTED
        else:
            self.status = HypothesisStatus.ACTIVE

    def add_support(self, obs_id: str, delta: float = 0.2):
        self.supporting_observations.append(obs_id)
        self.confidence = min(1.0, self.confidence + delta)
        self._refresh_status()

    def add_contradiction(self, obs_id: str, delta: float = 0.3):
        self.contradicting_observations.append(obs_id)
        self.confidence = max(0.0, self.confidence - delta)
        self._refresh_status()

import logging

class HypothesisEngine:
    """The agent's scientific notebook, maintaining and updating testable hypotheses."""
    
    def __init__(self):
        self.hypotheses: Dict[str, Hypothesis] = {}
        self._next_id = 1
        
    def add_hypothesis(self, description: str, target_object_id: Optional[str] = None, action: Optional[str] = None, expected_effect: Optional[str] = None, initial_confidence: float = 0.5) -> str:
        """Register a new hypothesis to test."""
        # Avoid exact duplicates
        for h in self.hypotheses.values():
            if h.description == description and h.target_object_id == target_object_id and h.action == action and h.expected_effect == expected_effect:
                return h.id
                
        h_id = f"Hyp_{self._next_id:03d}"
        self.hypotheses[h_id] = Hypothesis(
            id=h_id,
            description=description,
            target_object_id=target_object_id,
            action=action,
            expected_effect=expected_effect,
            confidence=initial_confidence
        )
        self.hypotheses[h_id]._refresh_status()
        self._next_id += 1
        logging.info(f"Generated hypothesis: {description} (Conf: {initial_confidence:.2f})")
        return h_id
        
    def get_active_hypotheses(self) -> List[Hypothesis]:
        return [h for h in self.hypotheses.values() if h.status == HypothesisStatus.ACTIVE]
        
    def get_verified_hypotheses(self) -> List[Hypothesis]:
        return [h for h in self.hypotheses.values() if h.status == HypothesisStatus.VERIFIED]
        
    def get_hypotheses_for_action(self, action: str) -> List[Hypothesis]:
        """Find active hypotheses that can be tested by taking this action."""
        return [h for h in self.get_active_hypotheses() 
                if (h.action == action or str(action) in h.description)]
                
    def evaluate_action_results(self, action: str, actual_state: 'SceneGraph', pre_state: 'SceneGraph', transition_model: 'TransitionModel'):
        """Evaluate active hypotheses against the actual observation, then update the transition model if verified."""
        import logging
        logging.info(f"Evaluating hypotheses for action: {action}")
        # Re-test even previously verified or rejected hypotheses.
        for hyp in self.hypotheses.values():
            if hyp.action != action or hyp.expected_effect not in ("moves", "changes_color"):
                continue
            old = pre_state.objects.get(hyp.target_object_id)
            current = actual_state.objects.get(hyp.target_object_id)
            if old is None or current is None:
                continue  # Missing correspondence is not a counterexample.
            effect = (old.centroid != current.centroid if hyp.expected_effect == "moves"
                      else old.color != current.color)
            if effect:
                hyp.add_support("obs_verified", delta=0.4)
            else:
                hyp.add_contradiction("obs_refuted", delta=0.4)
        # Concrete transition rules are learned separately from observed state changes,
        # rather than injecting a high-confidence rule from a hypothesis alone.
