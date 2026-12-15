import pytest
from analysis.calibration import CalibrationMonitor

def test_calibration_metrics_and_missing_data():
    monitor = CalibrationMonitor()
    assert monitor.summary()["brier"] is None
    monitor.observe(.8, True)
    monitor.observe(.2, False)
    assert monitor.summary()["brier"] == pytest.approx(.04)
    assert monitor.summary()["ece"] == pytest.approx(.2)
    with pytest.raises(ValueError):
        monitor.observe(1.2, False)
