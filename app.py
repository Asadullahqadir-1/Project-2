"""The page where you add a photo and see which pest it is.

    streamlit run app.py
"""

import os

import streamlit as st

import pests

UNSURE = 0.5

st.set_page_config(page_title="Jute pest finder", page_icon="🐛")
st.title("Which pest is this?")
st.write("Add a close photo of one insect on a jute plant.")


@st.cache_resource(show_spinner="Loading the model")
def model_and_names():
    return pests.load(os.environ.get("PEST_MODEL", "model"))


try:
    model, names = model_and_names()
except FileNotFoundError as error:
    st.error(str(error))
    st.stop()

photo = st.file_uploader("Photo", type=[ending.lstrip(".") for ending in sorted(pests.PHOTOS)])
if photo:
    try:
        answers = pests.guess(model, names, photo)
    except OSError:
        st.error("This file is not a photo that can be opened.")
        st.stop()
    st.image(photo, width=360)
    best, chance = answers[0]
    if chance < UNSURE:
        st.warning(f"Not sure. It looks most like **{best}**. A closer or sharper photo may help.")
    else:
        st.success(f"This looks like **{best}**.")
    for name, chance in answers:
        st.progress(chance, text=f"{name}: {chance:.0%}")
    st.caption("The model makes mistakes. Ask an expert before you spray.")

with st.expander(f"The {len(names)} pests it knows"):
    st.write(", ".join(names))
    st.write("It always picks one of these, even when the photo shows something else.")
