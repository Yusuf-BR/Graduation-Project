import streamlit as st
from streamlit_audio_recorder import audio_recorder

st.title("🎙️ Voice Recorder")

audio = audio_recorder()
if audio:
    st.audio(audio, format="audio/wav")
    st.success("✅ Audio recorded!")
