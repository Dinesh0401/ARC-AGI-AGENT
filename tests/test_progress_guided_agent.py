from agents.progress_guided_agent import ProgressGuidedAgent

def test_progress_credit_is_decayed_and_not_double_counted():
    agent = ProgressGuidedAgent(decay=.5)
    agent.observe_progress(0)
    agent.recent_contexts.extend([("discrete","ACTION1"),("discrete","ACTION2")])
    agent.observe_progress(None)
    assert not agent.progress_credit
    agent.observe_progress(1)
    assert agent.progress_credit[("discrete","ACTION1")] == .5
    assert agent.progress_credit[("discrete","ACTION2")] == 1
    agent.observe_progress(1)
    assert sum(agent.progress_credit.values()) == 1.5
    agent.reset()
    assert not agent.progress_credit

def test_terminal_progress_received_without_next_decision():
    agent = ProgressGuidedAgent()
    obs = {"frame":[[0]],"available_actions":["ACTION1"],"levels_completed":0}
    action = agent.choose_action([],obs)
    agent.record_step(obs,action,0,"WIN",frame=[[1]],info={"levels_completed":1})
    assert agent.progress_credit[("discrete","ACTION1")] == 1
