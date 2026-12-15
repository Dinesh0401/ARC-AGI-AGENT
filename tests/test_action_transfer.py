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
    assert set(result["summary"]) == {"cold_start", "transfer", "changed_mapping", "adaptive_shift"}
    assert all(row["steps"] <= 20 for row in result["episodes"])


def test_deterministic_counterexample_resets_transferred_rule():
    mem = ActionEvidence()
    for _ in range(30):
        mem.observe("A", (0, 0), (0, 1))
    mem.observe("A", (0, 0), (1, 0), revise=True)
    assert mem.revisions == 1
    assert "A" not in mem.reliable_mapping()
    mem.observe("A", (0, 0), (1, 0), revise=True)
    assert mem.reliable_mapping()["A"] == (1, 0)


def test_blocked_transition_can_falsify_a_stale_rule():
    mem = ActionEvidence()
    for _ in range(20):
        mem.observe("A", (0, 0), (0, 1))
    # Old rule predicts motion, but new rule is blocked at this boundary.
    mem.observe_deterministic("A", (0, 0), (0, 0), 5)
    assert "A" not in mem.reliable_mapping()
    assert mem.revisions == 1

def test_wall_collision_does_not_falsify_correct_rule():
    mem = ActionEvidence()
    for _ in range(2):
        mem.observe("A", (0, 0), (0, 1))
    mem.observe_deterministic("A", (0, 0), (0, 0), 5, {(0, 1)})
    assert mem.reliable_mapping()["A"] == (0, 1)
    assert mem.revisions == 0


def test_adaptive_shift_does_not_repeat_only_blocked_action():
    from learning.action_transfer import HiddenActionTask, run_episode
    import random
    env = HiddenActionTask(12, 7, max_steps=80)
    mem = ActionEvidence()
    for action in env.ACTIONS:
        dr, dc = env.ACTIONS[action]
        for _ in range(20):
            mem.observe(action, (2, 2), (2-dr, 2-dc))
    result = run_episode(env, mem, random.Random(12), revise=True)
    assert result["win"] or mem.revisions > 0
