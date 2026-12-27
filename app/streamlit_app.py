"""Hinglish hate speech checker: the project's demonstration tool.

Run it from the project folder:

    streamlit run app/streamlit_app.py

One post goes in. The screen shows three things about it:

    1. the prediction          what the model decides, and how sure it is
    2. the SHAP explanation    which words drove that decision
    3. the fragility flag      whether respelling the post changes the decision

The models and data live in `demo_models.py`. The SHAP and fragility code lives in
the `hinglish_hate` package. This file only draws the screen.
"""

import html

import altair as alt
import pandas as pd
import streamlit as st

import demo_models as demo
from hinglish_hate import script_profile
from hinglish_hate.attack import character_attack, romanisation_attack
from hinglish_hate.explain import explain_words
from hinglish_hate.fragility import THRESHOLD, check_fragility

ATTACKS = {"Spelling variants": romanisation_attack, "Character noise": character_attack}
SHARES = {"A quarter": 0.25, "Half": 0.5, "Every word": 1.0}
FLAGS = {"stable": ("✓ Stable", "No respelling changes the decision."),
         "sensitive": ("△ Sensitive", "Some respellings change the decision."),
         "fragile": ("⚠ Fragile", "At least half the respellings change the decision."),
         "untested": ("Not tested", "There was nothing here to respell.")}
RED, BLUE, ORANGE, INK, GREY = "#ec4647", "#257de0", "#f47230", "#191919", "#666666"
LABEL_SIZE = 14  # chart text, large enough to read on a projector


# ----------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Fitting the baseline models, about five seconds...")
def baselines():
    return demo.fit_baselines()


@st.cache_resource(show_spinner="Loading the model...")
def neural(name):
    return demo.load_neural(demo.saved_neural_models()[name])


def get_model(name):
    return baselines()[name] if name in baselines() else neural(name)


@st.cache_data
def test_posts():
    return demo.load_split("test")


@st.cache_data
def masked_words():
    return demo.load_masked_words()


@st.cache_data(show_spinner="Checking the post...")
def analyse(model_name, text, attack_name, share):
    """Everything the screen shows about one post on one model."""
    model = get_model(model_name)
    respellings, rounds = (10, 1) if model.slow else (30, 10)
    fragility = check_fragility(model.predict, text, ATTACKS[attack_name],
                                n=respellings, rate=SHARES[share])
    return fragility, explain_words(model.predict, text, rounds=rounds)


# ----------------------------------------------------------------- drawing
def shown(text, original=None):
    """The words of a post, with offensive ones starred out if the switch is on."""
    masked = masked_words() if st.session_state.star_out else set()
    return demo.mask_words(text, masked, original)


def decision(p_hate):
    return "Hate" if p_hate >= THRESHOLD else "Not hate"


def draw(chart, plot_height):
    """Show a chart, leaving room above and below the plot for the legend and axis."""
    st.altair_chart(chart.properties(height=plot_height + 140), width="stretch")


def upright(at, name, top, **style):
    """A labelled vertical line. The label moves to the left near the right-hand edge."""
    side = {"align": "right", "dx": -6} if at > 0.75 else {"align": "left", "dx": 6}
    where = alt.Chart(pd.DataFrame({"at": [at], "name": [name]})).encode(x="at:Q")
    return where.mark_rule(**style) + where.mark_text(
        baseline="top", color=INK, fontSize=LABEL_SIZE, **side).encode(
        y=alt.value(top), text="name:N")


def draw_summary(fragility):
    left, middle, right = st.columns(3)
    p = fragility.p_hate
    with left.container(border=True):
        st.metric("Decision", decision(p))
        st.caption(f"Probability of hate: {p:.2f}. The line is at {THRESHOLD:.2f}.")
    with middle.container(border=True):
        st.metric("Confidence (D)", f"{abs(2 * p - 1):.2f}")
        st.caption("0 is a coin toss, 1 is certain.")
    with right.container(border=True):
        label, meaning = FLAGS[fragility.flag]
        st.metric("Fragility flag", label)
        flips, tried = int(fragility.variants["flipped"].sum()), len(fragility.variants)
        st.caption(meaning if fragility.flag == "untested"
                   else f"{flips} of {tried} respellings change the decision.")


def draw_words(text, explanation, p_hate):
    st.subheader("Which words drove it")
    words = explanation.words.assign(shown=shown(text))
    strongest = max(words["effect"].abs().max(), 0.05)
    pieces = []
    for word, effect in zip(words["shown"], words["effect"]):
        colour = "236,70,71" if effect > 0 else "37,125,224"
        strength = 0.55 * abs(effect) / strongest
        pieces.append(f'<span title="{effect:+.2f}" style="background:rgba({colour},'
                      f'{strength:.2f});border-radius:4px;padding:2px 5px;margin:1px;'
                      f'display:inline-block">{html.escape(word)}</span>')
    st.markdown(f'<div style="font-size:1.15rem;line-height:2">{" ".join(pieces)}</div>',
                unsafe_allow_html=True)

    top = words.reindex(words["effect"].abs().sort_values(ascending=False).index).head(8)
    top = top.assign(row=[f"{w}{chr(8203) * i}" for i, w in enumerate(top["shown"])],
                     label=[f"{e:+.2f}" for e in top["effect"]],
                     side=["towards hate" if e > 0 else "away from hate" for e in top["effect"]])
    reach = max(top["effect"].abs().max(), 0.05) * 1.3
    base = alt.Chart(top).encode(
        y=alt.Y("row:N", sort=None, title=None),
        tooltip=[alt.Tooltip("shown:N", title="Word"),
                 alt.Tooltip("effect:Q", title="Effect", format="+.3f")])
    bars = base.mark_bar(size=16, cornerRadiusEnd=4).encode(
        x=alt.X("effect:Q", title="Change in the probability of hate",
                scale=alt.Scale(domain=[-reach, reach]), axis=alt.Axis(format="+.2f", tickCount=6)),
        color=alt.Color("side:N", title=None,
                        scale=alt.Scale(domain=["towards hate", "away from hate"],
                                        range=[RED, BLUE]),
                        legend=alt.Legend(orient="top")))
    right = base.transform_filter("datum.effect >= 0").mark_text(
        align="left", dx=5, color=INK, fontSize=LABEL_SIZE).encode(x="effect:Q", text="label:N")
    left = base.transform_filter("datum.effect < 0").mark_text(
        align="right", dx=-5, color=INK, fontSize=LABEL_SIZE).encode(x="effect:Q", text="label:N")
    draw(bars + right + left, plot_height=30 * len(top))
    st.caption(f"SHAP values. An empty post scores {explanation.base:.2f}. "
               f"Adding every word's effect gives {p_hate:.2f}.")


def draw_respelling(text, fragility):
    st.subheader("What respelling does")
    variants = fragility.variants
    if fragility.flag == "untested":
        st.info("The attack only respells Roman-script words of three letters or more.")
        return

    # Stack dots that share nearly the same probability, so that none is hidden.
    dots = variants.assign(
        outcome=["decision changed" if f else "decision kept" for f in variants["flipped"]],
        column=(variants["p_hate"] / 0.02).round() * 0.02)
    dots["height"] = dots.groupby("column").cumcount() + 1
    levels = max(12, dots["height"].max() + 3)
    circles = alt.Chart(dots).mark_circle(size=90, opacity=1, stroke="white").encode(
        x=alt.X("column:Q", title="Probability of hate", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".1f", tickCount=6)),
        y=alt.Y("height:Q", axis=None, scale=alt.Scale(domain=[0, levels])),
        color=alt.Color("outcome:N", title=None,
                        scale=alt.Scale(domain=["decision kept", "decision changed"],
                                        range=[BLUE, ORANGE]),
                        legend=alt.Legend(orient="top")),
        tooltip=[alt.Tooltip("p_hate:Q", title="Probability of hate", format=".2f"),
                 alt.Tooltip("outcome:N", title="Outcome")])
    chart = (upright(THRESHOLD, f"line {THRESHOLD:.2f}", 0, strokeDash=[6, 4], color=GREY)
             + upright(fragility.p_hate, "as written", 18, strokeWidth=2.5, color=INK)
             + circles)
    draw(chart, plot_height=13 * min(levels, 20))
    st.caption("Each dot is one respelling of the post.")

    examples = variants.drop_duplicates("text").sort_values("flipped", ascending=False).head(3)
    st.dataframe(pd.DataFrame({
        "Respelt post": [" ".join(shown(t, text)) for t in examples["text"]],
        "P(hate)": examples["p_hate"].round(2).to_numpy(),
        "Decision": [decision(p) for p in examples["p_hate"]]}),
        hide_index=True, width="stretch",
        column_config={"Respelt post": st.column_config.TextColumn(width=330),
                       "P(hate)": st.column_config.NumberColumn(format="%.2f", width=85),
                       "Decision": st.column_config.TextColumn(width=110)})


def draw_all_models(text, chosen, attack_name, share):
    st.subheader("The same post on every model")
    rows = []
    for name in dict.fromkeys([*baselines(), chosen]):
        fragility, _ = analyse(name, text, attack_name, share)
        rows.append({"Model": name, "Decision": decision(fragility.p_hate),
                     "Probability of hate": round(fragility.p_hate, 2),
                     "Respellings that change it":
                         f"{int(fragility.variants['flipped'].sum())} of {len(fragility.variants)}",
                     "Flag": FLAGS[fragility.flag][0]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                 column_config={"Probability of hate": st.column_config.NumberColumn(format="%.2f")})


def draw_guide():
    with st.expander("How to read this page"):
        st.markdown(
            "- **Decision.** The model gives each post a probability of hate. "
            f"At {THRESHOLD:.2f} or above it says hate.\n"
            "- **Which words drove it.** SHAP deletes words in many combinations and watches "
            "the probability move. Each word gets its average effect, and the effects add up "
            "to the prediction.\n"
            "- **Fragility flag.** The post is respelt 30 times. *Stable* means no respelling "
            "changed the decision, *sensitive* means fewer than half did, and *fragile* means "
            "half or more did.")
        reliability = demo.flag_reliability()
        if reliability is not None:
            st.markdown("How often the baseline was right on the 915 test posts, by flag:")
            st.dataframe(reliability, hide_index=True)


# ----------------------------------------------------------------- the page
def sidebar():
    with st.sidebar:
        st.header("Model")
        choices = [*baselines(), *demo.saved_neural_models()]
        chosen = st.radio("Model", choices, label_visibility="collapsed")
        try:
            model = get_model(chosen)
        except Exception as error:  # torch missing, no access to the base model, out of memory
            st.error(f"Could not load {chosen}, so the baseline is shown. {error}")
            chosen, model = demo.BASELINE, baselines()[demo.BASELINE]
        st.caption(model.about)
        card = model.scorecard
        st.markdown("**How far to trust it**")
        st.markdown(
            f"- Macro-F1 on its own test set: **{card.get('within_macro_f1', '-')}**\n"
            f"- Macro-F1 on HASOC 2022: **{card.get('cross_macro_f1', '-')}** "
            "(a coin toss scores 0.500)\n"
            f"- Share of hate posts it catches: **{card.get('hate_recall', 0):.0%}**")
        if model.slow:
            st.caption("No GPU found, so this model gets 10 respellings and a rougher SHAP run.")

        st.header("Respelling test")
        attack_name = st.radio("Attack", list(ATTACKS))
        share = st.radio("Words respelt", list(SHARES), index=2)
        st.toggle("Star out offensive words", value=True, key="star_out")
    return chosen, attack_name, share


def choose_post():
    """Return the post to check, and its corpus label when it came from the test set."""
    source = st.radio("Post", ["Type a post", "Use a test post"], horizontal=True,
                      label_visibility="collapsed", key="source")
    if source == "Type a post":
        with st.form("typed", border=False):
            box, button = st.columns([6, 1], vertical_alignment="bottom")
            text = box.text_area("Post to check", "I hate Mondays", max_chars=500, height=80)
            button.form_submit_button("Check post", type="primary", width="stretch")
        return text.strip(), None

    by_number = "Choose by row number"
    picked = st.selectbox("Test post", [*demo.EXAMPLES, by_number])
    row = (st.number_input("Row in the frozen test set", 0, len(test_posts()) - 1, 0)
           if picked == by_number else demo.EXAMPLES[picked])
    post = test_posts().iloc[row]
    return post["text"], int(post["label"])


def main():
    st.set_page_config(page_title="Hinglish hate speech checker", layout="wide")
    if tuple(int(n) for n in st.__version__.split(".")[:2]) < (1, 51):
        st.error(f"This page needs Streamlit 1.51 or newer, and this is {st.__version__}. "
                 "Run: pip install -U streamlit")
        st.stop()
    st.title("Hinglish hate speech checker")
    st.caption("A research demo. It is wrong about roughly one post in three, so it must not "
               "be used to moderate real people. Nothing typed here is saved.")

    chosen, attack_name, share = sidebar()
    text, label = choose_post()
    if not text:
        st.info("Type a post, then press Check post.")
        return
    if script_profile(text) == "mostly_devanagari":
        st.warning("This post is mostly in Devanagari. The models only learnt from posts in "
                   "Roman script, so ignore the result.")

    fragility, explanation = analyse(chosen, text, attack_name, share)
    if label is not None:
        # Written as HTML because the stars in masked words would be read as formatting.
        st.markdown(f'<div style="font-size:1.3rem">{html.escape(" ".join(shown(text)))}</div>',
                    unsafe_allow_html=True)
        corpus_label = "Hate" if label else "Not hate"
        agrees = corpus_label == decision(fragility.p_hate)
        st.markdown(f"Corpus label: **{corpus_label}**. "
                    f"The model {'agrees' if agrees else 'disagrees'}.")

    draw_summary(fragility)
    left, right = st.columns(2, gap="large")
    with left:
        draw_words(text, explanation, fragility.p_hate)
    with right:
        draw_respelling(text, fragility)
    draw_all_models(text, chosen, attack_name, share)
    draw_guide()


main()
