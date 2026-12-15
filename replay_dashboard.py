"""Read-only visual SDK replay explorer. Run: streamlit run replay_dashboard.py."""
import json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from analysis.episode_replay import replay_frame

st.set_page_config(page_title="ARC observation replay",layout="wide")
st.title("ARC observation replay")
st.caption("Recorded visible observations only. No simulation of unseen states or official score claim.")
upload=st.file_uploader("Upload SDK replay JSON",type=["json"])
if upload is None:
    st.info("Download sdk-outcomes from a replay-enabled GitHub Actions run and select sdk_replay.json.")
    st.stop()
try:
    report=json.load(upload)
    if report.get("source") != "arc_sdk":
        raise ValueError("not an SDK replay report")
    episodes=report["episodes"]
    if not episodes:
        raise ValueError("no recorded episodes")
    selected=st.selectbox("Episode",range(len(episodes)),format_func=lambda i:f'{episodes[i]["game"]} · {episodes[i]["policy"]} · seed {episodes[i]["seed"]}')
    replay=episodes[selected]["replay"]
    events=replay["events"]
    step=st.slider("Recorded action index",0,len(events),0) if events else 0
    current=replay_frame(replay,step)
    previous=replay_frame(replay,max(0,step-1))
    left,right=st.columns(2)
    for col,grid,title in ((left,previous,"Before"),(right,current,"After")):
        fig,ax=plt.subplots(figsize=(5,5))
        ax.imshow(grid,cmap="tab20",vmin=0,vmax=19,interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
        col.pyplot(fig)
        plt.close(fig)
    if step:
        event=events[step-1]
        st.write("Executed action",event["action"])
        st.write("Observed SDK status",event["status"])
        st.write("Reported levels completed",event["levels_completed"])
        if previous.shape == current.shape:
            st.metric("Changed visible cells",int(np.count_nonzero(previous!=current)))
    if events:
        rows=pd.DataFrame(events).drop(columns=["frame_key"])
        st.dataframe(rows,hide_index=True)
        st.download_button("Export timeline CSV",rows.to_csv(index=False),"timeline.csv","text/csv")
except (ValueError,TypeError,KeyError,AttributeError,IndexError) as exc:
    st.error(f"Invalid replay: {exc}")
