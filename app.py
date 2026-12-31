import streamlit as st
from fireworks_2027 import main

@st.cache_resource(show_spinner="Launching fireworks...")
def make_video():
    main("video.mp4")
    return "video.mp4"

st.video(make_video(), autoplay=True, loop=True, muted=True)
