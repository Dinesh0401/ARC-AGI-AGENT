import pytest
from analysis.episode_replay import EpisodeReplay,replay_frame
from benchmark.sdk_evaluation import run_sdk_game
from tests.test_sdk_evaluation import FakeAgent,FakeEnv

def test_replay_deduplicates_and_verifies_frames():
    obs={"frame":[[1,2]],"status":"NOT_FINISHED"}
    replay=EpisodeReplay(obs)
    replay.append("ACTION1",obs)
    replay.append("ACTION2",dict(obs,frame=[[2,1]],status="WIN"))
    data=replay.export()
    assert len(data["frames"])==2
    assert replay_frame(data,2).tolist()==[[2,1]]
    data["frames"][data["initial_key"]][0][0]=9
    with pytest.raises(ValueError,match="integrity"):
        replay_frame(data,0)

def test_sdk_capture_is_opt_in():
    kwargs={"agent":FakeAgent(),"env":FakeEnv(),"encode_action":lambda a:(a,None),"budget":3}
    assert "replay" not in run_sdk_game(**kwargs)
    result=run_sdk_game(**kwargs,capture_replay=True)
    assert len(result["replay"]["events"])==1
    assert replay_frame(result["replay"],1).tolist()==[[2]]
