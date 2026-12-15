from agents.cognitive_agent import CognitiveAgent

def test_adaptive_cognitive_handles_coordinate_only_actions():
    agent = CognitiveAgent(adaptive_planning=True,trace_file=None)
    obs = {"frame": [[0,0,0],[0,2,0],[0,0,0]],"available_actions":["ACTION6"]}
    action = agent.choose_action([obs],obs)
    assert action[0] == "ACTION6"
    assert 0 <= action[1] < 3 and 0 <= action[2] < 3
    assert agent.blackboard.plans["selected_action"].startswith("ACTION6(")
