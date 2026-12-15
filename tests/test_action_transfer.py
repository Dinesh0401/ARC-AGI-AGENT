from learning.action_transfer import ActionEvidence, run_transfer_experiment

def test_evidence_revision_and_copy():
    mem = ActionEvidence()
    mem.observe("A", (0, 0), (0, 0))
    assert mem.reliable_mapping() == {}
    for _ in range(2):
        mem.observe("A", (0, 0), (0, 1))
    assert mem.reliable_mapping() == {"A": (0, 1)}
    clone = mem.copy()
    clone.observe("A", (0, 0), (1, 0))
    assert clone.reliable_mapping() == {}
    assert mem.reliable_mapping() == {"A": (0, 1)}

def test_transfer_experiment_reproducible():
    result = run_transfer_experiment(train=8, test=5)
    assert result == run_transfer_experiment(train=8, test=5)
    assert set(result["summary"]) == {"cold_start", "transfer", "changed_mapping"}
    assert all(row["steps"] <= 20 for row in result["episodes"])
