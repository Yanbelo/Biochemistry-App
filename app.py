import os
from dataclasses import dataclass
from typing import List, Dict, Tuple
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------
# Config & global settings
# ----------------------------
st.set_page_config(page_title="Biochemistry Tutor", layout="wide")
APP_VERSION = "1.1.0"

# ----------------------------
# Deterministic core (math)
# ----------------------------
@dataclass
class KineticsParams:
    Vmax: float   # rate units
    Km: float     # concentration units

def mm_rate(params: KineticsParams, S: float) -> float:
    """Michaelis–Menten: v = Vmax*S / (Km + S)"""
    Vmax, Km = params.Vmax, params.Km
    denom = Km + S
    return (Vmax * S) / denom if denom != 0 else np.nan

def inhibition_rate(params: KineticsParams, S: float, inhibitor: str,
                    I: float, Ki: float) -> float:
    """
    Competitive:      v = Vmax*S / (alpha*Km + S)
    Noncompetitive:   v = (Vmax/alpha) * S / (Km + S)
    Uncompetitive:    v = (Vmax/alpha) * S / (Km/alpha + S)
    where alpha = 1 + I/Ki
    """
    Vmax, Km = params.Vmax, params.Km
    if inhibitor == "None":
        return mm_rate(params, S)
    if Ki <= 0:
        return mm_rate(params, S)  # guard
    alpha = 1.0 + (I / Ki)

    if inhibitor == "Competitive":
        denom = alpha * Km + S
        return (Vmax * S) / denom if denom != 0 else np.nan
    elif inhibitor == "Noncompetitive (pure)":
        Vmax_eff = Vmax / alpha
        denom = Km + S
        return (Vmax_eff * S) / denom if denom != 0 else np.nan
    elif inhibitor == "Uncompetitive":
        Vmax_eff = Vmax / alpha
        Km_eff = Km / alpha
        denom = Km_eff + S
        return (Vmax_eff * S) / denom if denom != 0 else np.nan
    else:
        return mm_rate(params, S)

def generate_curve(params: KineticsParams,
                   S_max: float,
                   n: int = 300,
                   inhibitor: str = "None",
                   I: float = 0.0,
                   Ki: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    S_vals = np.linspace(0, S_max, n)
    v_vals = np.array([inhibition_rate(params, s, inhibitor, I, Ki) for s in S_vals], dtype=float)
    return S_vals, v_vals

def lineweaver_burk(S: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (1/S, 1/v) for S>0 and v>0."""
    mask = (S > 0) & (v > 0)
    return 1.0 / S[mask], 1.0 / v[mask]

def eadie_hofstee(S: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return (v/[S], v) for S>0."""
    mask = (S > 0)
    return v[mask] / S[mask], v[mask]

# ----------------------------
# Knowledge pack (embedded)
# ----------------------------
KNOWLEDGE_PACK: List[Dict[str, str]] = [
    {"id": "K1", "topic": "EnzymeKinetics", "tag": "definition",
     "content": "Km is the substrate concentration at which v = 1/2 Vmax."},
    {"id": "K2", "topic": "EnzymeKinetics", "tag": "equation",
     "content": "v = (Vmax * [S]) / (Km + [S])"},
    {"id": "K3", "topic": "Glycolysis", "tag": "step",
     "content": "PFK-1 catalyzes F6P → F1,6BP; major control point."},
    {"id": "K4", "topic": "Glycolysis", "tag": "ledger",
     "content": "Net yield per glucose (glycolysis): 2 ATP, 2 NADH, 2 pyruvate."},
    {"id": "K5", "topic": "EnzymeKinetics", "tag": "hint",
     "content": "At [S] ≫ Km, v approaches Vmax; at [S] → 0, v → 0."},
]

# ----------------------------
# Optional LLM helper (safe fallback if not configured)
# ----------------------------
def llm_hint(user_prompt: str) -> str:
    """
    Tries to use OpenAI's Python client if OPENAI_API_KEY is set.
    Falls back to a deterministic, keyword-based hint generator.
    """
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
    if not api_key:
        return _offline_hint(user_prompt)

    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        system = (
            "You are a biochemistry TA. Provide hints only (no final numeric answers). "
            "Prefer equations in LaTeX and keep ≤150 words."
        )
        facts = "\n".join(f"- {row['content']}" for row in KNOWLEDGE_PACK)
        user = f"[CONTEXT]\nLearner question:\n{user_prompt}\n\nRelevant facts:\n{facts}"
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            temperature=0.2,
            max_tokens=250,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"_OpenAI not available ({e}). Using offline hints._\n\n" + _offline_hint(user_prompt)

def _offline_hint(user_prompt: str) -> str:
    text = (user_prompt or "").lower()
    relevant = []
    for row in KNOWLEDGE_PACK:
        c = row["content"]
        if any(k in text for k in ["km", "vmax", "michaelis", "rate", "enzyme", "inhibit"]):
            if row["topic"] == "EnzymeKinetics":
                relevant.append(c)
        if any(k in text for k in ["glycolysis", "pfk", "atp", "nad", "pyruvate", "lactate"]):
            if row["topic"] == "Glycolysis":
                relevant.append(c)
    relevant = list(dict.fromkeys(relevant))[:4]
    bullets = "\n".join(f"- {r}" for r in relevant) or "- Use the simulator and v = (Vmax·[S])/(Km+[S])."
    return (
        "Here are a couple of hints (no final answers):\n"
        f"{bullets}\n\n"
        "• At [S] = Km, v = 1/2·Vmax; as [S] ≫ Km, v → Vmax.\n"
        "• Try the **Enzyme kinetics** module with your parameters."
    )

# ----------------------------
# UI helpers (plots)
# ----------------------------
def plot_mm(S_vals: np.ndarray, v_vals: np.ndarray, title="Michaelis–Menten"):
    fig, ax = plt.subplots()
    ax.plot(S_vals, v_vals, linewidth=2)
    ax.set_xlabel("[S] (arbitrary units)")
    ax.set_ylabel("v (rate)")
    ax.set_title(title)
    st.pyplot(fig)

def plot_xy(x: np.ndarray, y: np.ndarray, xlab: str, ylab: str, title: str):
    fig, ax = plt.subplots()
    ax.scatter(x, y, s=14)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_title(title)
    st.pyplot(fig)

# ----------------------------
# Sidebar & module routing
# ----------------------------
with st.sidebar:
    st.header("Modules")
    module = st.radio(
        "Select a module:",
        ["Enzyme kinetics", "Glycolysis explorer", "Practice & hints", "About"]
    )
    st.caption(f"Version {APP_VERSION}")

# ----------------------------
# Module: Enzyme kinetics
# ----------------------------
if module == "Enzyme kinetics":
    st.title("Michaelis–Menten & Inhibition Simulator")

    colL, colR = st.columns(2, gap="large")

    with colL:
        st.subheader("Parameters")
        Vmax = st.number_input("Vmax", min_value=0.0, value=100.0, step=1.0)
        Km = st.number_input("Km", min_value=0.0, value=10.0, step=0.5)
        S = st.number_input("[S] (substrate concentration)", min_value=0.0, value=5.0, step=0.5)

        inhibitor = st.selectbox("Inhibitor model",
                                 ["None", "Competitive", "Noncompetitive (pure)", "Uncompetitive"])
        I = 0.0
        Ki = 10.0
        if inhibitor != "None":
            I = st.number_input("[I] (inhibitor concentration)", min_value=0.0, value=5.0, step=0.5)
            Ki = st.number_input("Ki (inhibition constant)", min_value=0.0001, value=10.0, step=0.5)

        Smax = st.slider("Plot up to [S] (x-axis max)", min_value=1.0, max_value=500.0, value=100.0)
        params = KineticsParams(Vmax=Vmax, Km=Km)

        v_now = inhibition_rate(params, S, inhibitor, I, Ki)
        st.metric("Instantaneous rate v", f"{v_now:.4f}")

        st.latex(r"v = \frac{V_{\max}[S]}{K_m + [S]}")
        st.caption("Inhibition transforms Vmax and/or Km as indicated by the selected model.")

    with colR:
        st.subheader("Curves & transforms")
        S_vals, v_vals = generate_curve(params, Smax, n=300, inhibitor=inhibitor, I=I, Ki=Ki)
        show_baseline = st.checkbox("Overlay uninhibited baseline", value=True)

        # Michaelis–Menten curve
        plot_mm(S_vals, v_vals, title="Michaelis–Menten curve")

        # Overlay vs baseline
        if show_baseline and inhibitor != "None":
            S0, v0 = generate_curve(params, Smax, n=300, inhibitor="None", I=0, Ki=1)
            fig, ax = plt.subplots()
            ax.plot(S_vals, v_vals, label=inhibitor, linewidth=2)
            ax.plot(S0, v0, label="No inhibitor", linestyle="--")
            ax.set_xlabel("[S] (arbitrary units)")
            ax.set_ylabel("v (rate)")
            ax.set_title("Overlay: inhibited vs baseline")
            ax.legend()
            st.pyplot(fig)

        # Linear transforms
        st.markdown("**Linear transforms** (diagnostic)")
        c1, c2 = st.columns(2)
        with c1:
            x_lb, y_lb = lineweaver_burk(S_vals, v_vals)
            if x_lb.size > 1:
                plot_xy(x_lb, y_lb, "1/[S]", "1/v", "Lineweaver–Burk")
            else:
                st.info("Lineweaver–Burk not shown (need S>0 and v>0).")
        with c2:
            x_eh, y_eh = eadie_hofstee(S_vals, v_vals)
            if x_eh.size > 1:
                plot_xy(x_eh, y_eh, "v/[S]", "v", "Eadie–Hofstee")
            else:
                st.info("Eadie–Hofstee not shown (need S>0).")

    st.divider()
    st.markdown(
        "💡 **Concept checks**: At [S] = Km, v ≈ ½·Vmax. Competitive: Km↑, Vmax same. "
        "Pure noncompetitive: Vmax↓, Km same. Uncompetitive: Vmax↓ & Km↓ by same factor."
    )

# ----------------------------
# Module: Glycolysis explorer
# ----------------------------
elif module == "Glycolysis explorer":
    st.title("Glycolysis Explorer")
    st.write("Trace steps, control points, and the ATP/NADH ledger.")

    steps = [
        ("1. Hexokinase (HK)", "Glucose → G6P; uses 1 ATP"),
        ("2. Phosphoglucose isomerase", "G6P ↔ F6P"),
        ("3. Phosphofructokinase-1 (PFK-1)", "F6P → F1,6BP; **key regulatory step**; uses 1 ATP"),
        ("4. Aldolase", "F1,6BP ↔ DHAP + GAP"),
        ("5. Triose phosphate isomerase", "DHAP ↔ GAP"),
        ("6. GAPDH", "GAP → 1,3-BPG; yields 1 NADH ×2"),
        ("7. Phosphoglycerate kinase (PGK)", "1,3-BPG → 3-PG; yields 1 ATP ×2"),
        ("8. Phosphoglycerate mutase", "3-PG ↔ 2-PG"),
        ("9. Enolase", "2-PG ↔ PEP + H2O"),
        ("10. Pyruvate kinase", "PEP → Pyruvate; yields 1 ATP ×2"),
    ]
    df = pd.DataFrame(steps, columns=["Step", "Notes"])
    st.table(df)

    st.markdown("**Net (per glucose):** 2 ATP (substrate-level), 2 NADH, 2 pyruvate.")
    fate = st.selectbox(
        "Pyruvate fate (contextual note)",
        ["Aerobic (→ Acetyl-CoA)", "Anaerobic (→ Lactate in muscle)", "Fermentation (→ Ethanol in yeast)"]
    )
    if "Aerobic" in fate:
        st.info("Under aerobic conditions, NADH feeds the electron transport chain; full oxidation yields much more ATP.")
    elif "Lactate" in fate:
        st.info("In hypoxia, NADH is reoxidized via lactate dehydrogenase, regenerating NAD⁺ to sustain glycolysis.")
    else:
        st.info("In yeast, pyruvate → acetaldehyde → ethanol; NADH is reoxidized to NAD⁺.")

# ----------------------------
# Module: Practice & hints
# ----------------------------
elif module == "Practice & hints":
    st.title("Practice & Hints (LLM-assisted, no final answers)")
    st.markdown(
        "Paste a problem or concept you’re stuck on. The assistant gives **concise hints** "
        "and points you to the deterministic tools; it will not provide final graded answers."
    )

    q = st.text_area("Your question", placeholder="E.g., With Vmax=80 and Km=5 mM, what is v at [S]=10 mM?")
    colA, colB = st.columns(2)
    with colA:
        api_present = bool(os.getenv("OPENAI_API_KEY", "").strip())
        st.caption(f"OPENAI_API_KEY detected: {'✅' if api_present else '❌'}")
    with colB:
        st.caption(f"Model: {os.getenv('OPENAI_MODEL', 'gpt-4o-mini')}")

    if st.button("Get hint"):
        if not q.strip():
            st.warning("Please paste a question first.")
        else:
            st.markdown(llm_hint(q))

    with st.expander("Enable OpenAI hints (optional)"):
        st.write(
            "Set environment variables **before launching** Streamlit:\n"
            "```python\nimport os\nos.environ['OPENAI_API_KEY'] = 'sk-...'\n# os.environ['OPENAI_MODEL'] = 'gpt-4o-mini'\n```"
        )

# ----------------------------
# Module: About
# ----------------------------
else:
    st.title("About this app")
    st.write(
        "This teaching app demonstrates a workflow for building dependable, LLM-assisted "
        "biochemistry tools: keep math and grading **deterministic**, and use an LLM only for narrative hints."
    )
    st.markdown(
        "- Michaelis–Menten simulator with optional inhibition models\n"
        "- Glycolysis step ledger (payoff & control points)\n"
        "- Practice panel with guard-railed hints"
    )
    st.caption("Built with Streamlit • NumPy • Matplotlib • Optional OpenAI client")
    st.code("v = (Vmax * [S]) / (Km + [S])", language="text")
    st.markdown("---")
    st.text(f"Version {APP_VERSION}")
