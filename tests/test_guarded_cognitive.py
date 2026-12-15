from agents.guarded_cognitive import GuardedCognitiveAgent

def test_guarded_policy_handles_click_only_grid():
    agent = GuardedCognitiveAgent(seed=5)
    obs = {"frame": [[1, 0], [0, 2]], "available_actions": ["ACTION6"]}
    action = agent.choose_action([obs], obs)
    assert action[0] == "ACTION6"
    assert 0 <= action[1] < 2 and 0 <= action[2] < 2
    agent.reset()
    assert agent.last_key is None
    assert not agent.frontier.attempts
