from agents.cognitive_agent import CognitiveAgent

def test_memory_alias_follows_reset():
    agent = CognitiveAgent(trace_file=None)
    original = agent.memory
    agent.reset()
    assert agent.memory is agent.memory_agent.memory
    assert agent.memory is not original

def test_terminal_observation_and_explicit_solved_fact():
    agent = CognitiveAgent(trace_file=None)
    agent.memory.knowledge_base.update_fact("solved", {"value": False})
    assert not agent.is_done([], {})
    assert agent.is_done([], {"status": "GAME_OVER"})
    agent.memory.knowledge_base.update_fact("solved", {"value": True})
    assert agent.is_done([], {})
