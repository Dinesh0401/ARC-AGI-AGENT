from agents.effect_guided_agent import EffectGuidedAgent, final_key

def test_final_frame_ignores_transient_animation():
    assert final_key({"frame":[[[1]],[[2]]]}) == final_key({"frame":[[2]]})

def test_effect_evidence_counts_observed_transitions():
    agent = EffectGuidedAgent(seed=3)
    obs = {"frame":[[0,0],[0,1]],"available_actions":["ACTION1"]}
    agent.choose_action([],obs)
    agent.choose_action([],dict(obs,frame=[[0,1],[0,0]]))
    assert agent.trials[("discrete","ACTION1")] == 1
    assert agent.effects[("discrete","ACTION1")] == 1
    agent.reset()
    assert not agent.trials

def test_effect_policy_clicks_are_valid_and_nonrepeating_on_small_grid():
    obs = {"frame":[[0]*4 for _ in range(4)],"available_actions":["ACTION6"]}
    agent = EffectGuidedAgent(seed=3)
    actions = [agent.choose_action([],obs) for _ in range(16)]
    assert len(set(actions)) == 16
    assert all(0 <= x < 4 and 0 <= y < 4 for _,x,y in actions)
