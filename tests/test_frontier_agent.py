from agents.frontier_agent import FrontierAgent, candidate_actions, observation_key

def obs(n):
    return {"frame": [[n]], "available_actions": ["ACTION1", "ACTION2"]}

def test_frontier_probes_both_actions():
    agent = FrontierAgent(seed=3)
    a = agent.choose_action([], obs(0))
    b = agent.choose_action([], obs(0))
    assert a != b

def test_frontier_routes_to_known_unexplored_state():
    agent = FrontierAgent()
    a, b = observation_key(obs(0)), observation_key(obs(1))
    from collections import Counter
    agent.available = {a: ["ACTION1", "ACTION2"], b: ["ACTION1", "ACTION2"]}
    agent.attempts[(a, "ACTION1")] = agent.attempts[(a, "ACTION2")] = 1
    agent.edges[(a, "ACTION1")] = Counter({b: 1})
    assert agent._route_to_frontier(a) == "ACTION1"

def test_clicks_are_bounded_and_valid():
    actions = candidate_actions({"frame": [[0]*7]*3, "available_actions": ["RESET", "ACTION6"]})
    assert 1 <= len(actions) <= 16
    assert all(a[0] == "ACTION6" and 0 <= a[1] < 7 and 0 <= a[2] < 3 for a in actions)
