from planning.strategy_selector import StrategySelector

def test_selector_explores_then_exploits():
    selector = StrategySelector(["search", "explore"], exploration=0)
    assert selector.select(["search", "explore"]) == "search"
    selector.observe("search", 0)
    assert selector.select(["search", "explore"]) == "explore"
    selector.observe("explore", 1)
    assert selector.select(["search", "explore"]) == "explore"
    assert selector.select(["search"]) == "search"
    assert selector.select([]) is None
