from perception.click_candidates import click_candidates
from agents.frontier_agent import candidate_actions

def test_small_visible_object_has_click_candidate():
    grid = [[0]*12 for _ in range(10)]
    grid[3][7] = 2
    assert (7,3) in click_candidates(grid, 16)
    actions = candidate_actions({"frame": grid, "available_actions": ["ACTION6"]}, object_clicks=True)
    assert ("ACTION6",7,3) in actions
    assert len(actions) <= 16

def test_click_candidates_stay_in_bounds():
    for grid in ([[0]], [[[0,1],[1,0]],[[0,0],[0,2]]]):
        points = click_candidates(grid,4)
        assert 1 <= len(points) <= 4
