"""ExoFind: Streamlit demo for the 1D CNN Kepler transit classifier.

Needs in the same folder: exofind_cnn.pt, demo_examples.npz
Run:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter

N_POINTS = 3197  # flux values per star in the Kaggle Kepler dataset

st.set_page_config(page_title="ExoFind", page_icon="🪐", layout="wide")


# --- Model: must match the architecture used in training exactly ---
class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        def block(i, o, k):
            return nn.Sequential(
                nn.Conv1d(i, o, k, padding=k // 2),
                nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(4),
            )

        self.f = nn.Sequential(
            block(1, 16, 11), block(16, 32, 11), block(32, 64, 5),
            nn.AdaptiveMaxPool1d(1), nn.Flatten(),
        )
        self.h = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.5), nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.h(self.f(x)).squeeze(1)


# --- Preprocessing: identical to preprocess_v2 from training ---
def preprocess_v2(f):
    f = np.asarray(f, dtype=float)
    f = np.nan_to_num(f, nan=np.nanmedian(f))
    f = f - savgol_filter(f, 301, 2)                      # remove slow stellar trend
    med = np.median(f)
    sigma = 1.4826 * np.median(np.abs(f - med)) + 1e-9    # robust std (MAD)
    f = (f - med) / sigma
    return np.clip(f, -20, 4)                             # cap lone spikes, keep dips


@st.cache_resource
def load_model():
    model = CNN()
    model.load_state_dict(torch.load("exofind_cnn.pt", map_location="cpu"))
    model.eval()
    return model


@st.cache_data
def load_examples():
    d = np.load("demo_examples.npz")
    return {k: d[k] for k in d.files}


@torch.no_grad()
def predict(model, x):
    t = torch.tensor(np.asarray(x), dtype=torch.float32).view(1, 1, -1)
    return float(torch.sigmoid(model(t)).item())


def parse_upload(file):
    df = pd.read_csv(file, header=None)
    vals = pd.to_numeric(pd.Series(df.values.ravel()), errors="coerce").to_numpy(dtype=float)
    vals = vals[~np.isnan(vals)]                          # drops header text / blanks
    if len(vals) == N_POINTS + 1 and vals[0] in (1.0, 2.0):
        vals = vals[1:]                                   # drop a leading LABEL value
    if len(vals) != N_POINTS:
        raise ValueError(
            f"Expected {N_POINTS} flux values (one Kepler light curve), found {len(vals)}."
        )
    return vals


def plot_curves(raw, proc):
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.2))
    ax[0].plot(raw, lw=0.5)
    ax[0].set_title("Raw flux")
    smooth = np.convolve(proc, np.ones(15) / 15, mode="same")
    ax[1].plot(proc, lw=0.5, alpha=0.6)
    ax[1].plot(smooth, c="red", lw=1)
    ax[1].set_title("Flattened and robust-scaled (model input)")
    for a in ax:
        a.set_xlabel("time step")
    fig.tight_layout()
    return fig


def verdict(p, thr):
    if p >= thr:
        st.success(f"Flagged as a planet **candidate** (probability {p:.2f} ≥ threshold {thr:.2f}). "
                   "A candidate is not a confirmed planet.")
    else:
        st.info(f"Not flagged (probability {p:.2f} < threshold {thr:.2f}).")


# --- UI ---
st.title("🪐 ExoFind: Kepler transit classifier")
st.caption("A 1D CNN that screens Kepler light curves for planet-like transits.")

model = load_model()
ex = load_examples()

threshold = st.sidebar.slider("Decision threshold", 0.05, 0.95, 0.50, 0.05)
st.sidebar.markdown(
    "Lower threshold: more planets found, more false alarms.  \n"
    "Higher threshold: fewer false alarms, more planets missed.  \n\n"
    "At 0.5 in cross-validation: recall ≈ 0.77, precision ≈ 0.60."
)

tab1, tab2, tab3 = st.tabs(["Example stars", "Upload a light curve", "About"])

with tab1:
    n = len(ex["idx"])
    choice = st.selectbox("Pick an example", range(n), format_func=lambda i: f"Example {i + 1}")
    raw = ex["raw"][choice]
    proc = preprocess_v2(raw)
    p_oof = float(ex["oof"][choice])
    truth = "planet" if int(ex["y"][choice]) == 1 else "no planet"

    c1, c2 = st.columns(2)
    c1.metric("Planet probability", f"{p_oof:.2f}")
    c2.metric("Label in the dataset", truth)
    verdict(p_oof, threshold)
    st.pyplot(plot_curves(raw, proc))
    st.caption(
        "The probability shown is an out-of-fold prediction: it comes from a model that never "
        "saw this star during training. The examples include one missed planet and one false alarm on purpose."
    )
    st.download_button(
        "Download this raw curve as CSV (to test the upload tab)",
        data=",".join(f"{v:.6f}" for v in raw),
        file_name=f"example_{choice + 1}.csv",
        mime="text/csv",
    )

with tab2:
    st.write(f"Upload a CSV with **{N_POINTS} flux values** from one Kepler light curve "
             "(one row or one column).")
    up = st.file_uploader("Light curve CSV", type=["csv", "txt"])
    if up is not None:
        try:
            raw = parse_upload(up)
            proc = preprocess_v2(raw)
            p = predict(model, proc)
            st.metric("Planet probability", f"{p:.2f}")
            verdict(p, threshold)
            st.pyplot(plot_curves(raw, proc))
        except Exception as e:
            st.error(f"Could not read that file: {e}")

with tab3:
    st.markdown(
        """
**Data.** Kaggle "Kepler Labelled Time Series Data" (NASA Kepler): 5,657 stars, 42 confirmed planets.

**Preprocessing.** Savitzky-Golay detrending, robust (MAD) scaling, spike capping.

**Model.** Three Conv1D blocks with a global max pool and a small dense head. Trained with a
planet-oversampling sampler and augmentation (time shift, reversal, noise).

**Results** (5×3 repeated stratified cross-validation, mean ± std): PR-AUC 0.70 ± 0.19,
recall 0.77, precision 0.60 at threshold 0.5. A random forest scored PR-AUC 0.53 and logistic
regression 0.33 on the same inputs.

**Limitations.**
- Only 42 positives, so results are indicative, not definitive.
- Input must be Kepler-format light curves of the same length. Other telescopes are not supported.
- Output is a candidate score, not a discovery. Real planets need follow-up confirmation.
- Eclipsing binaries and variable stars are the main false-alarm sources.
"""
    )
