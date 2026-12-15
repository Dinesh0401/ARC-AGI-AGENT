from agents.progressive_frontier import ProgressiveFrontierAgent

def test_repeated_screen_explores_all_cells_before_repeating():
    obs = {"frame": [[0]*6 for _ in range(5)], "available_actions": ["ACTION6"]}
    agent = ProgressiveFrontierAgent(seed=7, expansion_batch=4)
    actions = [agent.choose_action([], obs) for _ in range(30)]
    assert len(set(actions)) == 30
    assert all(0 <= x < 6 and 0 <= y < 5 for _,x,y in actions)
    assert agent.choose_action([], obs) in actions

def test_progressive_seed_is_reproducible():
    obs = {"frame": [[0]*8 for _ in range(8)], "available_actions": ["ACTION6"]}
    a,b = ProgressiveFrontierAgent(seed=12), ProgressiveFrontierAgent(seed=12)
    assert [a.choose_action([],obs) for _ in range(32)] == [b.choose_action([],obs) for _ in range(32)]
