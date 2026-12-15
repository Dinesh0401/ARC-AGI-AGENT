from agents.cognitive_agent import CognitiveAgent

def test_adaptive_feedback_tracks_observed_transition():
    agent = CognitiveAgent(adaptive_planning=True, trace_file=None)
    first = {"frame": [[1, 0], [0, 2]], "available_actions": ["ACTION1"]}
    second = {"frame": [[0, 1], [0, 2]], "available_actions": ["ACTION1"]}
    agent.choose_action([first], first)
    agent.choose_action([first, second], second)
    assert sum(agent.planner_agent.strategy.counts.values()) == 1
    agent.reset()
    assert sum(agent.planner_agent.strategy.counts.values()) == 0
