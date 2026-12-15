from submission.competition_agent import CompetitionCognitiveAgent

def test_competition_profiles_current_pipeline():
    agent = CompetitionCognitiveAgent()
    obs = {"frame": [[1, 0], [0, 2]], "available_actions": ["ACTION1"]}
    assert agent.choose_action([obs], obs) == "ACTION1"
    assert agent.profiler.get_summary()["total_act"]["calls"] == 1
