"""Interactive Streamlit front end for the included genetic algorithm demos."""

from __future__ import annotations

from collections import Counter
import html
import json
import math
import secrets
from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from ga_blueprint import (
    EvolutionConfig,
    GeneticAlgorithm,
    LandscapeProblem,
    PhraseProblem,
)
from ga_blueprint.guide import render_how_this_works


PAPER = "#fffaf0"
CREAM = "#f2eddf"
CHARCOAL = "#292a26"
MINT = "#a7d7c5"
BLUE = "#9db7d5"
CORAL = "#d98778"
YELLOW = "#e5ca74"
LAVENDER = "#b8acd0"
WARM_GRAY = "#d6cdbd"

ORIGIN_COLORS = {
    "initial": WARM_GRAY,
    "survivor": MINT,
    "crossover": BLUE,
    "mutation": CORAL,
    "new": YELLOW,
}
ORIGIN_LABELS = {
    "initial": "Initial",
    "survivor": "Survivor",
    "crossover": "Crossover",
    "mutation": "Mutation",
    "new": "New",
}
ORIGIN_SYMBOLS = {
    "initial": "I",
    "survivor": "S",
    "crossover": "X",
    "mutation": "M",
    "new": "N",
}
PLOTLY_ORIGIN_SYMBOLS = {
    "initial": "square",
    "survivor": "circle",
    "crossover": "square",
    "mutation": "diamond",
    "new": "square",
}
LANDSCAPE_ORIGIN_COLORS = {**ORIGIN_COLORS, "initial": YELLOW}
PLAYBACK_SPEEDS = tuple(step / 4 for step in range(1, 13))
GENERATION_MIX_SLIDERS = (
    ("configured_survive", "Survive", 5, 90),
    ("configured_crossover", "Crossover", 0, 90),
    ("configured_mutation", "Mutation", 0, 90),
    ("configured_random_new", "Random newcomers", 0, 90),
)
GENERATION_MIX_STEP = 5
PHRASE_DEFAULT_SURVIVE_PERCENT = 25
PHRASE_DEFAULT_CROSSOVER_PERCENT = 15
PHRASE_DEFAULT_MUTATION_PERCENT = 50
PHRASE_DEFAULT_RANDOM_PERCENT = 10
LANDSCAPE_DEFAULT_POPULATION_SIZE = 30
LANDSCAPE_DEFAULT_SURVIVE_PERCENT = 20
LANDSCAPE_DEFAULT_CROSSOVER_PERCENT = 20
LANDSCAPE_DEFAULT_MUTATION_PERCENT = 30
LANDSCAPE_DEFAULT_RANDOM_PERCENT = 30
# Preserve the cadence previously reached at 1.75× as the new 1× Normal.
NORMAL_PLAYBACK_DELAY_SECONDS = 0.48 / 1.75
LANDSCAPE_COLORSCALE = [
    [0.0, "#d6cdbd"],
    [0.28, BLUE],
    [0.52, MINT],
    [0.76, YELLOW],
    [1.0, CORAL],
]
LANDSCAPE_DYNAMIC_TRACE_INDICES = (1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13)
LANDSCAPE_IMPROVEMENT_TOLERANCE = 1e-6
LANDSCAPE_GOAL_TOLERANCE_PERCENT = 0.5
LANDSCAPE_SEED_UPPER_BOUND = 2**31
LANDSCAPE_PAGE_SEED_KEY = "landscape_page_seed"


def playback_speed_label(multiplier: float) -> str:
    value = f"{multiplier:.2f}".rstrip("0").rstrip(".")
    normal_label = " · Normal" if multiplier == 1.0 else ""
    return f"Speed: {value}×{normal_label}"


def remember_playback_speed(speed_key: str, preference_key: str) -> None:
    speed = st.session_state.get(speed_key)
    if speed in PLAYBACK_SPEEDS:
        st.session_state[preference_key] = speed


def landscape_seed_for_page() -> int:
    """Return the stable seed for the current landscape selection cycle."""
    if LANDSCAPE_PAGE_SEED_KEY not in st.session_state:
        st.session_state[LANDSCAPE_PAGE_SEED_KEY] = secrets.randbelow(
            LANDSCAPE_SEED_UPPER_BOUND
        )
    return int(st.session_state[LANDSCAPE_PAGE_SEED_KEY])


def randomize_landscape_seed() -> int:
    """Choose a different seed and keep the configuration input in sync."""
    previous = st.session_state.get(LANDSCAPE_PAGE_SEED_KEY)
    seed = secrets.randbelow(LANDSCAPE_SEED_UPPER_BOUND)
    while previous is not None and seed == int(previous):
        seed = secrets.randbelow(LANDSCAPE_SEED_UPPER_BOUND)
    st.session_state[LANDSCAPE_PAGE_SEED_KEY] = seed
    if "configured_landscape_seed" in st.session_state:
        st.session_state["configured_landscape_seed"] = seed
    return seed


def landscape_goal_fitness(problem: LandscapeProblem) -> float:
    """Compute the relative goal even if Streamlit cached an older problem class."""
    tolerance_percent = float(
        getattr(
            problem,
            "goal_tolerance_percent",
            LANDSCAPE_GOAL_TOLERANCE_PERCENT,
        )
    )
    return problem.reference_peak_fitness * (1 - tolerance_percent / 100)


def make_landscape_problem(
    *,
    lower_bound: float = -6.0,
    upper_bound: float = 6.0,
    mutation_scale: float = 0.55,
    seed: int,
) -> LandscapeProblem:
    """Build a seeded problem while tolerating a stale hot-reloaded class."""
    try:
        return LandscapeProblem(
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            mutation_scale=mutation_scale,
            seed=seed,
        )
    except TypeError as error:
        if "seed" not in str(error):
            raise
        return LandscapeProblem(
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            mutation_scale=mutation_scale,
        )


def landscape_problem_seed(problem: LandscapeProblem, fallback: int = 112) -> int:
    """Read the terrain seed, including during a backend hot reload."""
    return int(getattr(problem, "seed", fallback))


st.set_page_config(
    page_title="Watch a Population Evolve",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root {
        --paper: #fffaf0;
        --cream: #f2eddf;
        --ink: #292a26;
        --mint: #a7d7c5;
        --blue: #9db7d5;
        --coral: #d98778;
        --yellow: #e5ca74;
        --lavender: #b8acd0;
        --warm-gray: #d6cdbd;
        --title-accent: #a64f43;
        --origin-initial: #d6cdbd;
        --origin-survivor: #a7d7c5;
        --origin-crossover: #9db7d5;
        --origin-mutation: #d98778;
        --origin-new: #e5ca74;
    }

    html, body, [class*="st-"] {
        color: var(--ink);
    }

    [data-testid="stAppViewContainer"] {
        background: var(--cream);
    }

    [data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    #MainMenu {
        display: none !important;
    }

    [data-testid="stMain"] {
        scrollbar-gutter: stable;
    }

    .block-container {
        max-width: 1800px;
        padding-top: .8rem;
        padding-bottom: 1.2rem;
    }

    .hero-panel {
        background: var(--paper);
        border: 3px solid var(--ink);
        border-radius: 3px;
        box-shadow: 5px 5px 0 var(--blue);
        margin: 0 5px .65rem 0;
        padding: .55rem 1rem .65rem;
    }

    .hero-meta {
        align-items: center;
        display: flex;
        flex-wrap: wrap;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: .72rem;
        font-weight: 750;
        gap: .75rem;
        justify-content: space-between;
        letter-spacing: .12em;
        text-transform: uppercase;
    }

    .hero-title {
        font-family: "Arial Black", "Helvetica Neue", Arial, sans-serif;
        font-size: clamp(1.75rem, 3.2vw, 3rem);
        letter-spacing: -.055em;
        line-height: .95;
        margin: .35rem 0 0;
        text-transform: uppercase;
    }

    .title-accent { color: var(--title-accent); }

    .section-label {
        border-left: 6px solid var(--coral);
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: .73rem;
        font-weight: 850;
        letter-spacing: .13em;
        margin: .55rem 0 .35rem;
        padding-left: .65rem;
        text-transform: uppercase;
    }

    .stage-heading {
        align-items: baseline;
        display: flex;
        gap: 1rem;
        justify-content: space-between;
        margin: .55rem 0 .35rem;
    }

    .stage-heading .section-label {
        flex: 0 0 auto;
        margin: 0;
    }

    .stage-hint {
        color: #938d83;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: .66rem;
        line-height: 1.2;
        text-align: right;
    }

    .sidebar-index {
        color: #665f54;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: .69rem;
        font-weight: 800;
        letter-spacing: .12em;
        text-transform: uppercase;
    }

    div[class*="st-key-start_experiment_panel"] {
        background: var(--paper);
        border: 3px dashed var(--ink);
        border-radius: 2px;
        margin-top: .75rem;
        padding: clamp(1.2rem, 4vw, 2.5rem);
    }

    div[class*="st-key-start_experiment_panel"]
    div[data-testid="stHorizontalBlock"] {
        margin: 0 auto;
        max-width: 980px;
    }

    .story-panel {
        background: var(--paper);
        border: 2px solid var(--ink);
        border-radius: 2px;
        box-shadow: 4px 4px 0 var(--lavender);
        align-items: center;
        display: grid;
        gap: .2rem .65rem;
        grid-template-columns: minmax(14rem, .8fr) minmax(28rem, 2fr);
        margin: .15rem 4px .2rem 0;
        padding: .25rem .45rem;
    }

    .story-panel p {
        font-size: .7rem;
        line-height: 1.15;
        margin: .05rem 0 0;
    }

    .composition-strip {
        display: grid;
        gap: .2rem;
        grid-template-columns: repeat(auto-fit, minmax(7rem, 1fr));
        margin: 0;
        width: 100%;
    }

    .composition-block {
        border: 2px solid var(--ink);
        color: var(--ink);
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: .61rem;
        font-weight: 850;
        min-width: 0;
        padding: .15rem .25rem;
        text-align: center;
        text-transform: uppercase;
        white-space: nowrap;
    }

    .origin-initial { --origin-color: var(--origin-initial); }
    .origin-survivor { --origin-color: var(--origin-survivor); }
    .origin-crossover { --origin-color: var(--origin-crossover); }
    .origin-mutation { --origin-color: var(--origin-mutation); }
    .origin-new { --origin-color: var(--origin-new); }

    .composition-block, .origin-badge {
        background: var(--origin-color);
    }

    .origin-legend {
        display: flex;
        flex-wrap: wrap;
        gap: .35rem;
        margin: .3rem 0 .45rem;
    }

    .origin-badge {
        border: 2px solid var(--ink);
        border-radius: 1px;
        display: inline-block;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: .65rem;
        font-weight: 850;
        padding: .16rem .35rem;
        text-transform: uppercase;
        white-space: nowrap;
    }

    div[class*="st-key-landscape_stage_"] {
        background: var(--paper);
        border: 2px solid var(--ink);
        box-shadow: 4px 4px 0 var(--warm-gray);
        padding: .35rem .45rem .15rem;
    }

    div[class*="st-key-landscape_stage_"] .origin-legend {
        border-bottom: 1px solid #9f978a;
        margin: 0;
        padding: .15rem 0 .4rem;
    }

    div[class*="st-key-landscape_stage_"] .js-plotly-plot:focus-visible {
        outline: 3px solid var(--lavender);
        outline-offset: -3px;
    }

    .best-path-badge {
        align-items: center;
        background: var(--paper);
        border: 2px solid var(--ink);
        display: inline-flex;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: .65rem;
        font-weight: 850;
        gap: .35rem;
        padding: .16rem .35rem;
        text-transform: uppercase;
        white-space: nowrap;
    }

    .best-path-line {
        background: var(--ink);
        display: inline-block;
        height: 3px;
        position: relative;
        width: 1.6rem;
    }

    .best-path-line::after {
        background: var(--yellow);
        border: 1px solid var(--ink);
        content: "";
        height: 6px;
        position: absolute;
        right: .15rem;
        top: -2px;
        width: 6px;
    }

    .population-register {
        background: var(--paper);
        border: 2px solid var(--ink);
        box-shadow: 4px 4px 0 var(--warm-gray);
        max-height: 392px;
        overflow: auto;
    }

    .population-register.population-focus {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        max-height: none;
        overflow: visible;
    }

    .population-register.population-all {
        max-height: none;
        overflow: visible;
    }

    .population-focus .population-row {
        border-right: 1px solid #9f978a;
    }

    .population-row {
        align-items: center;
        border-bottom: 1px solid #9f978a;
        border-left: 7px solid var(--origin-color);
        display: grid;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        gap: .45rem;
        grid-template-columns: 2.3rem minmax(9rem, 1fr) 6rem 5.4rem;
        min-height: 2.25rem;
        padding: .3rem .45rem;
    }

    .population-row.origin-new { border-left-style: dashed; }
    .population-row:last-child { border-bottom: 0; }
    .population-rank, .population-score { font-size: .72rem; font-weight: 800; }
    .population-score { text-align: right; }
    .population-genome { letter-spacing: .035em; overflow-wrap: anywhere; }

    .gene {
        border-bottom: 2px solid transparent;
        display: inline-block;
        min-width: .58em;
        text-align: center;
    }

    .gene-match { border-bottom-color: var(--ink); font-weight: 900; }
    .gene-origin-crossover { background: var(--origin-crossover); }
    .gene-origin-mutation {
        background: var(--origin-mutation);
        border-bottom-style: dotted;
    }
    .gene-origin-new { background: var(--origin-new); }
    .gene-origin-initial { background: var(--origin-initial); }

    .measurement-strip {
        background: var(--paper);
        border: 2px solid var(--ink);
        box-shadow: 4px 4px 0 var(--warm-gray);
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        margin: 0 4px 4px 0;
    }

    .measurement-strip.compact-measurements {
        min-height: 58px;
    }

    .compact-measurements .measurement-item {
        padding: .25rem .4rem;
    }

    .compact-measurements .measurement-label {
        font-size: .56rem;
    }

    .compact-measurements .measurement-value {
        font-size: .9rem;
    }

    .measurement-item {
        border-bottom: 1px solid #9f978a;
        padding: .42rem .55rem;
    }

    .measurement-item:nth-child(odd) { border-right: 1px solid #9f978a; }
    .measurement-item:nth-child(n+3) { border-bottom: 0; }

    .measurement-label {
        display: block;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: .62rem;
        font-weight: 850;
        letter-spacing: .08em;
        text-transform: uppercase;
    }

    .measurement-value {
        display: block;
        font-family: "Arial Black", "Helvetica Neue", Arial, sans-serif;
        font-size: 1.05rem;
        line-height: 1.2;
        margin-top: .08rem;
    }

    .fitness-panel {
        background: var(--paper);
        border: 2px solid var(--ink);
        box-shadow: 4px 4px 0 var(--blue);
        height: 220px;
        margin: 0 4px 4px 0;
        overflow: hidden;
        padding: .35rem .55rem .25rem;
    }

    .fitness-panel svg {
        display: block;
        height: 185px;
        width: 100%;
    }

    .fitness-panel.workspace-fitness-panel {
        height: 320px;
        margin-top: .15rem;
        padding: .3rem .5rem .15rem;
    }

    .workspace-fitness-panel svg {
        height: 290px;
    }

    .chart-axis, .chart-tick, .chart-reference, .chart-goal {
        fill: var(--ink);
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }

    .chart-axis {
        font-size: 11px;
        font-weight: 850;
        letter-spacing: .08em;
        text-transform: uppercase;
    }

    .chart-tick { font-size: 10px; }

    .chart-reference {
        font-size: 9px;
        font-weight: 850;
        letter-spacing: .05em;
    }

    .chart-goal {
        fill: #3f6658;
        font-size: 9px;
        font-weight: 850;
        letter-spacing: .05em;
    }

    .fitness-legend {
        display: flex;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: .64rem;
        font-weight: 800;
        gap: .8rem;
        justify-content: space-between;
        text-transform: uppercase;
    }

    .hotkey-panel {
        align-items: center;
        color: #625c52;
        display: flex;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: .58rem;
        height: 2.1rem;
        gap: .35rem;
        justify-content: space-between;
        line-height: 1.25;
        padding: 0 .1rem;
        text-align: left;
        text-transform: uppercase;
    }

    .hotkey-item {
        align-items: center;
        display: inline-flex;
        gap: .2rem;
        white-space: nowrap;
    }

    .hotkey-panel kbd {
        background: var(--cream);
        border: 1px solid var(--ink);
        border-radius: 2px;
        box-shadow: 1px 1px 0 var(--ink);
        color: var(--ink);
        font-family: inherit;
        font-size: .55rem;
        padding: .08rem .2rem;
    }

    div[class*="_auto_advance"] { display: none !important; }

    div[class*="st-key-playback_"][class*="_reset_top_x"] {
        display: none !important;
    }

    div[class*="st-key-configured_"][class*="_wheel_"],
    div[class*="st-key-configured_"][class*="_double_click_reset"] {
        display: none !important;
    }

    div[class*="st-key-reselect_landscape"] {
        display: none !important;
    }

    div[class*="st-key-compact_controls_"] {
        gap: .25rem;
    }

    div[class*="st-key-compact_controls_"] .stButton > button {
        min-height: 2rem;
    }

    div[class*="st-key-compact_controls_"] label p {
        font-size: .68rem;
    }

    div[class*="st-key-playback_console_"] {
        background: var(--paper);
        border: 3px solid var(--ink);
        border-radius: 2px;
        box-shadow: 3px 3px 0 var(--warm-gray);
        margin: .05rem 4px .05rem 0;
        padding: .2rem .4rem .45rem;
    }

    div[class*="st-key-playback_console_"] {
        gap: .15rem;
    }

    div[class*="st-key-playback_console_"] .stButton > button {
        box-shadow: 2px 2px 0 var(--ink);
        transform: none;
    }

    div[class*="st-key-playback_console_"] .stButton > button:hover,
    div[class*="st-key-playback_console_"] .stButton > button:active {
        box-shadow: 2px 2px 0 var(--ink);
        transform: none;
    }

    div[class*="st-key-playback_console_"]
    div[class*="st-key-"][class$="_play"] .stButton > button {
        font-variant-numeric: tabular-nums;
        min-width: 0;
        white-space: nowrap;
    }

    div[class*="st-key-playback_console_"]
    [data-testid="stElementContainer"]:has(.control-box-label) {
        min-height: .7rem;
    }

    div[class*="st-key-playback_console_"]
    [data-testid="stElementContainer"]:has(.hotkey-panel) {
        min-height: 2.1rem;
    }

    div[class*="st-key-playback_"][class*="_speed"]
    .stSelectbox,
    div[class*="st-key-playback_"][class*="_speed"]
    .react-aria-ComboBox,
    div[class*="st-key-playback_"][class*="_speed"]
    .react-aria-ComboBox > div,
    div[class*="st-key-playback_"][class*="_speed"]
    .stSelectbox input[role="combobox"] {
        height: 1.9rem;
        min-height: 1.9rem;
    }

    .control-box-label {
        align-items: baseline;
        color: #665f54;
        display: flex;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: .6rem;
        font-weight: 850;
        justify-content: space-between;
        letter-spacing: .08em;
        line-height: 1;
        text-transform: uppercase;
    }

    div[class*="st-key-lower_workbench_"] {
        gap: .25rem;
    }

    div[class*="st-key-inspector_panel_"] {
        background: var(--paper);
        border: 2px solid var(--ink);
        border-radius: 2px;
        box-shadow: 4px 4px 0 var(--lavender);
        flex: 0 0 320px !important;
        gap: .2rem;
        height: 320px;
        margin: .15rem 4px 4px 0;
        overflow: hidden;
        padding: .28rem .42rem .18rem;
    }

    div[class*="st-key-inspector_panel_"] .story-panel {
        background: transparent;
        border: 0;
        border-radius: 0;
        box-shadow: none;
        margin: 0;
        padding: 0;
    }

    div[class*="st-key-inspector_panel_"]
    [data-testid="stElementContainer"]:has(.story-panel) {
        min-height: 60px;
    }

    div[class*="st-key-inspector_panel_"] .measurement-strip {
        box-shadow: none;
        margin: 0;
        transform: none;
    }

    div[class*="st-key-lower_workbench_"] .story-panel {
        display: block;
    }

    div[class*="st-key-lower_workbench_"] .story-copy {
        align-items: baseline;
        display: flex;
        gap: .75rem;
        justify-content: space-between;
    }

    div[class*="st-key-lower_workbench_"] .story-copy p {
        flex: 1;
        margin: 0;
    }

    div[class*="st-key-lower_workbench_"] .story-copy .sidebar-index {
        flex: none;
        white-space: nowrap;
    }

    div[class*="st-key-lower_workbench_"] .composition-strip {
        margin-top: .2rem;
    }

    div[class*="st-key-lower_workbench_"] .composition-block {
        align-items: center;
        display: flex;
        font-size: .68rem;
        justify-content: space-between;
        min-height: 30px;
        padding: .22rem .45rem;
    }

    .composition-label {
        min-width: 0;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    .composition-share {
        flex: none;
        margin-left: .65rem;
        text-align: right;
    }

    div[class*="st-key-population_filter_"] {
        margin-top: .4rem;
    }

    div[class*="st-key-lower_workbench_"] .compact-measurements {
        grid-template-columns: repeat(4, minmax(0, 1fr));
        min-height: 46px;
    }

    div[class*="st-key-lower_workbench_"]
    .compact-measurements .measurement-item {
        border-bottom: 0;
        border-right: 1px solid #9f978a;
        padding: .16rem .35rem;
    }

    div[class*="st-key-lower_workbench_"]
    .compact-measurements .measurement-item:last-child {
        border-right: 0;
    }

    div[class*="st-key-lower_workbench_"] [data-testid="stSliderTickBar"] {
        display: none;
    }

    div[class*="st-key-playback_"][class*="_generation"] [data-testid="stSlider"],
    div[class*="st-key-playback_"][class*="_top_x"] [data-testid="stSlider"] {
        transform: translateY(10px);
    }

    div[class*="st-key-playback_"][class*="_top_x"]
    [data-testid="stSlider"]:has([role="group"][data-disabled="true"]) {
        filter: grayscale(1);
        opacity: .42;
    }

    [data-testid="stSegmentedControl"] button {
        border: 2px solid var(--ink) !important;
        border-radius: 2px !important;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: .67rem;
        min-height: 2rem;
    }

    [data-testid="stSegmentedControl"] button[aria-pressed="true"] {
        background: var(--lavender) !important;
        border-color: var(--ink) !important;
        font-weight: 850;
    }

    div[class*="st-key-quick_start"] button,
    div[class*="st-key-configured_run"] button {
        background: var(--yellow) !important;
        border-width: 3px !important;
        box-shadow: 6px 6px 0 var(--ink) !important;
        font-family: "Arial Black", "Helvetica Neue", Arial, sans-serif !important;
        font-size: 1.15rem !important;
        min-height: 4rem !important;
    }

    div[class*="st-key-quick_start"] button:hover,
    div[class*="st-key-configured_run"] button:hover {
        box-shadow: 2px 2px 0 var(--ink) !important;
    }

    .sequence-card {
        background: var(--paper);
        border: 3px solid var(--ink);
        border-radius: 2px;
        box-shadow: 5px 5px 0 var(--mint);
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: clamp(1.1rem, 2.2vw, 1.75rem);
        letter-spacing: .08em;
        margin: 0 5px .45rem 0;
        overflow-wrap: anywhere;
        padding: .8rem 1rem;
    }

    .gene-hit {
        background: var(--mint);
        border-bottom: 2px solid var(--ink);
        color: var(--ink);
    }

    .gene-miss {
        color: #81796d;
    }

    div[data-testid="stMetric"] {
        background: var(--paper);
        border: 2px solid var(--ink);
        border-radius: 2px;
        box-shadow: 4px 4px 0 var(--warm-gray);
        min-height: 72px;
        padding: .45rem .7rem;
    }

    div[data-testid="stMetricLabel"] {
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: .72rem;
        font-weight: 800;
        letter-spacing: .07em;
        text-transform: uppercase;
    }

    div[data-testid="stMetricValue"] {
        font-family: "Arial Black", "Helvetica Neue", Arial, sans-serif;
        font-size: 1.35rem;
    }

    div[data-testid="stPlotlyChart"], div[data-testid="stDataFrame"] {
        background: var(--paper);
        border: 2px solid var(--ink);
        border-radius: 2px;
        box-shadow: 4px 4px 0 var(--warm-gray);
        margin: 0 4px 4px 0;
        padding: .25rem;
    }

    div[data-testid="stPlotlyChart"] { overflow: hidden; }

    div[data-testid="stForm"] {
        background: var(--paper);
        border: 2px solid var(--ink);
        border-radius: 2px;
        box-shadow: 4px 4px 0 var(--warm-gray);
        padding: .8rem;
    }

    .stButton > button, .stFormSubmitButton > button,
    [data-testid="stBaseButton-primary"], [data-testid="stBaseButton-secondary"] {
        background: var(--paper);
        border: 2px solid var(--ink);
        border-radius: 2px;
        box-shadow: 3px 3px 0 var(--ink);
        color: var(--ink);
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: .76rem;
        font-weight: 800;
        min-height: 2.25rem;
        text-transform: uppercase;
    }

    .stButton > button:hover, .stFormSubmitButton > button:hover {
        background: var(--yellow);
        border-color: var(--ink);
        color: var(--ink);
        transform: translate(2px, 2px);
        box-shadow: 1px 1px 0 var(--ink);
    }

    .stButton > button:focus-visible, .stFormSubmitButton > button:focus-visible,
    input:focus-visible, textarea:focus-visible {
        outline: 3px solid var(--coral) !important;
        outline-offset: 2px;
    }

    div.st-key-configure_button [data-testid="stIconMaterial"] {
        font-size: 1.35rem;
        line-height: 1;
    }

    div[role="radiogroup"] {
        gap: .45rem;
    }

    div[role="radiogroup"] label {
        background: var(--paper);
        border: 2px solid var(--ink);
        border-radius: 2px;
        margin-right: 0;
        padding: .4rem .7rem;
    }

    div[role="radiogroup"] label:has(input:checked) {
        background: var(--lavender);
        box-shadow: 3px 3px 0 var(--ink);
        font-weight: 800;
    }

    [data-baseweb="input"] > div,
    [data-baseweb="select"] > div,
    [data-baseweb="textarea"] > div {
        background: var(--paper) !important;
        border: 2px solid var(--ink) !important;
        border-radius: 2px !important;
    }

    [data-baseweb="slider"] [role="slider"],
    [data-testid="stSliderThumbValue"] {
        background: var(--coral) !important;
        border: 2px solid var(--ink) !important;
        border-radius: 1px !important;
        box-shadow: 2px 2px 0 var(--ink);
    }

    div.st-key-configured_survive {
        --generation-mix-color: var(--mint);
    }

    div.st-key-configured_crossover {
        --generation-mix-color: var(--blue);
    }

    div.st-key-configured_mutation {
        --generation-mix-color: var(--coral);
    }

    div.st-key-configured_random_new {
        --generation-mix-color: var(--yellow);
    }

    div.st-key-configured_survive [data-testid="stWidgetLabel"],
    div.st-key-configured_crossover [data-testid="stWidgetLabel"],
    div.st-key-configured_mutation [data-testid="stWidgetLabel"],
    div.st-key-configured_random_new [data-testid="stWidgetLabel"] {
        border-left: 6px solid var(--generation-mix-color);
        padding-left: .45rem;
    }

    div.st-key-configured_survive [data-testid="stSliderThumbValue"],
    div.st-key-configured_crossover [data-testid="stSliderThumbValue"],
    div.st-key-configured_mutation [data-testid="stSliderThumbValue"],
    div.st-key-configured_random_new [data-testid="stSliderThumbValue"],
    div.st-key-configured_survive [data-baseweb="slider"] [role="slider"],
    div.st-key-configured_crossover [data-baseweb="slider"] [role="slider"],
    div.st-key-configured_mutation [data-baseweb="slider"] [role="slider"],
    div.st-key-configured_random_new [data-baseweb="slider"] [role="slider"] {
        background: var(--generation-mix-color) !important;
    }

    div.st-key-configured_survive
        [data-testid="stSlider"] [role="group"] > div > div:has(input[type="range"]),
    div.st-key-configured_crossover
        [data-testid="stSlider"] [role="group"] > div > div:has(input[type="range"]),
    div.st-key-configured_mutation
        [data-testid="stSlider"] [role="group"] > div > div:has(input[type="range"]),
    div.st-key-configured_random_new
        [data-testid="stSlider"] [role="group"] > div > div:has(input[type="range"]) {
        background: var(--generation-mix-color) !important;
    }

    div.st-key-configured_survive
        [data-testid="stSlider"] [role="group"] > div > div:first-child,
    div.st-key-configured_crossover
        [data-testid="stSlider"] [role="group"] > div > div:first-child,
    div.st-key-configured_mutation
        [data-testid="stSlider"] [role="group"] > div > div:first-child,
    div.st-key-configured_random_new
        [data-testid="stSlider"] [role="group"] > div > div:first-child {
        background-color: var(--generation-mix-color) !important;
        background-blend-mode: luminosity;
    }

    [data-testid="stCaptionContainer"], .stCaption {
        color: #625c52;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }

    div[data-testid="stPopover"] > button {
        background: var(--mint);
    }

    div[class*="st-key-configuration_panel"] {
        background: var(--paper);
        border: 3px solid var(--ink) !important;
        border-radius: 2px !important;
        box-shadow: 4px 4px 0 var(--mint);
        margin: .35rem 4px .5rem 0;
        padding: .65rem;
    }

    button[data-baseweb="tab"] {
        background: var(--paper);
        border: 2px solid var(--ink);
        border-radius: 2px 2px 0 0;
        color: var(--ink);
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: .72rem;
        font-weight: 800;
        padding: .35rem .65rem;
        text-transform: uppercase;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        background: var(--mint);
    }

    [data-baseweb="tab-highlight"] {
        background: var(--ink) !important;
        height: 3px;
    }

    hr {
        border-color: var(--ink);
        border-width: 2px 0 0;
    }

    @media (max-width: 700px) {
        .block-container { padding: .6rem .55rem 1.5rem; }
        .hero-panel { box-shadow: 4px 4px 0 var(--blue); }
        .hero-title { letter-spacing: -.05em; }
        .stage-heading { align-items: flex-start; }
        .stage-hint { font-size: .58rem; }
        div[data-testid="stMetric"] { min-height: 68px; }
        .population-register.population-focus {
            display: block;
            max-height: none;
        }
        .story-panel { display: block; }
        .composition-strip { margin-top: .4rem; }
        .measurement-strip.compact-measurements { min-height: 0; }
        div[class*="st-key-lower_workbench_"] .compact-measurements {
            grid-template-columns: repeat(2, minmax(0, 1fr));
        }
        div[class*="st-key-lower_workbench_"]
        .compact-measurements .measurement-item {
            border-bottom: 1px solid #9f978a;
        }
        div[class*="st-key-inspector_panel_"] {
            flex: 1 1 auto !important;
            height: auto;
            overflow: visible;
        }
        div[class*="st-key-inspector_panel_"] .measurement-strip {
            transform: none;
        }
    }

    @media (max-height: 900px) and (min-width: 900px) {
        .hero-title { margin-bottom: 0; }
        .section-label { margin-top: .35rem; }
        div[data-testid="stMetric"] { min-height: 64px; }
    }

    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            scroll-behavior: auto !important;
            transition-duration: .001ms !important;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def set_app_view(view: str) -> None:
    st.session_state["app_view"] = view


def reset_population_controls() -> None:
    """Let the selected demo supply its defaults for the shared widgets."""
    st.session_state.pop("configured_population_size", None)
    for key, _, _, _ in GENERATION_MIX_SLIDERS:
        st.session_state.pop(key, None)


def toggle_configuration() -> None:
    opening = not st.session_state.get("configuration_open", False)
    st.session_state["configuration_open"] = opening
    active_experiment = st.session_state.get("experiment")
    if opening and isinstance(active_experiment, tuple) and len(active_experiment) >= 4:
        run_serial = int(active_experiment[3])
        st.session_state[f"playback_{run_serial}_playing"] = False


if st.session_state.get("app_view", "workbench") == "guide":
    render_how_this_works(lambda: set_app_view("workbench"))
    st.stop()


def style_figure(figure: go.Figure, *, height: int) -> go.Figure:
    figure.update_layout(
        height=height,
        paper_bgcolor=PAPER,
        plot_bgcolor=PAPER,
        font={
            "color": CHARCOAL,
            "family": "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
        },
        margin={"l": 20, "r": 20, "t": 45, "b": 20},
        legend={
            "bgcolor": PAPER,
            "bordercolor": CHARCOAL,
            "borderwidth": 1,
            "orientation": "h",
            "y": 1.12,
        },
        xaxis={"gridcolor": WARM_GRAY, "linecolor": CHARCOAL, "mirror": True},
        yaxis={"gridcolor": WARM_GRAY, "linecolor": CHARCOAL, "mirror": True},
    )
    return figure


def evolution_chart(result: Any, generation: int, *, height: int = 330) -> go.Figure:
    history = result.history[: generation + 1]
    generations = [snapshot.generation for snapshot in history]
    best = [snapshot.best_fitness for snapshot in history]
    average = [snapshot.average_fitness for snapshot in history]
    upper = [
        min(snapshot.best_fitness, snapshot.average_fitness + snapshot.fitness_stdev)
        for snapshot in history
    ]
    lower = [snapshot.average_fitness - snapshot.fitness_stdev for snapshot in history]

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=generations,
            y=upper,
            mode="lines",
            line={"width": 0},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    figure.add_trace(
        go.Scatter(
            x=generations,
            y=lower,
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor="rgba(157, 183, 213, .28)",
            name="population spread",
            hoverinfo="skip",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=generations,
            y=average,
            mode="lines",
            line={"color": BLUE, "width": 3},
            name="average fitness",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=generations,
            y=best,
            mode="lines+markers",
            line={"color": CORAL, "width": 3},
            marker={"color": CORAL, "line": {"color": CHARCOAL, "width": 1}},
            name="best fitness",
        )
    )
    figure.update_layout(
        hovermode="x unified",
        xaxis_title="Generation",
        yaxis_title="Fitness",
    )
    return style_figure(figure, height=height)


def origin_badge(method: str, visual_method: str | None = None) -> str:
    label = ORIGIN_LABELS[method]
    symbol = ORIGIN_SYMBOLS[method]
    return (
        f'<span class="origin-badge origin-{visual_method or method}" '
        f'title="Reproduction method: {label}">{symbol} · {label}</span>'
    )


def origin_legend() -> str:
    badges = "".join(origin_badge(method) for method in ORIGIN_LABELS)
    return f'<div class="origin-legend" aria-label="Reproduction legend">{badges}</div>'


def landscape_legend() -> str:
    badges = "".join(
        origin_badge(method, "new" if method == "initial" else method)
        for method in ORIGIN_LABELS
    )
    path = (
        '<span class="best-path-badge">'
        '<span class="best-path-line" aria-hidden="true"></span>Best path</span>'
    )
    return (
        '<div class="origin-legend" aria-label="Fitness field legend">'
        f"{badges}{path}</div>"
    )


def phrase_genes(
    candidate: str,
    target: str,
    method: str,
    changed_gene_indices: tuple[int, ...],
) -> str:
    changed = set(changed_gene_indices)
    genes = []
    for index, (actual, expected) in enumerate(zip(candidate, target)):
        classes = ["gene"]
        descriptions = []
        if actual == expected:
            classes.append("gene-match")
            descriptions.append("matches target")
        if index in changed:
            classes.append(f"gene-origin-{method}")
            descriptions.append(f"introduced by {ORIGIN_LABELS[method].lower()}")
        visible = "&nbsp;" if actual == " " else html.escape(actual)
        title = html.escape(", ".join(descriptions) or "unchanged gene")
        genes.append(
            f'<span class="{" ".join(classes)}" title="{title}">{visible}</span>'
        )
    return "".join(genes)


def highlighted_phrase(
    candidate: str,
    target: str,
    method: str,
    changed_gene_indices: tuple[int, ...],
) -> str:
    genes = phrase_genes(candidate, target, method, changed_gene_indices)
    return (
        f'<div class="sequence-card origin-{method}">'
        f"{origin_badge(method)} <span>{genes}</span></div>"
    )


def ranked_population(
    snapshot: Any, limit: int
) -> list[tuple[int, Any, float, str, tuple[int, ...]]]:
    return [
        (rank, genome, fitness, method, changed_indices)
        for rank, (genome, fitness, method, changed_indices) in enumerate(
            zip(
                snapshot.genomes[:limit],
                snapshot.fitness_scores[:limit],
                snapshot.creation_methods[:limit],
                snapshot.changed_gene_indices[:limit],
            ),
            start=1,
        )
    ]


def phrase_population_register(
    population: list[tuple[int, str, float, str, tuple[int, ...]]],
    target: str,
    *,
    expanded: bool,
) -> str:
    rows = []
    for rank, candidate, fitness, method, changed_indices in population:
        genes = phrase_genes(candidate, target, method, changed_indices)
        rows.append(
            f'<div class="population-row origin-{method}">'
            f'<span class="population-rank">#{rank}</span>'
            f'<span class="population-genome">{genes}</span>'
            f"{origin_badge(method)}"
            f'<span class="population-score">{fitness:.0f}/{len(target)}</span>'
            "</div>"
        )
    expanded_class = " population-all" if expanded else ""
    return (
        f'<div class="population-register population-focus{expanded_class}" '
        'aria-label="Evolving population samples">'
        f"{''.join(rows)}</div>"
    )


def generation_story(
    snapshot: Any,
    previous: Any | None,
    improvement_tolerance: float = 0.0,
) -> str:
    counts = Counter(snapshot.creation_methods)
    if snapshot.generation == 0:
        summary = "Random starting population; these scores establish the baseline."
    else:
        change = snapshot.best_fitness - previous.best_fitness
        change_label = f"{change:.6f}".rstrip("0").rstrip(".")
        summary = (
            f"Best fitness improved by {change_label}."
            if change > improvement_tolerance
            else "Best fitness held steady while the population explored."
        )

    blocks = []
    population_size = max(1, len(snapshot.creation_methods))
    for method, label in ORIGIN_LABELS.items():
        count = counts[method]
        if count == 0:
            continue
        percentage = 100 * count / population_size
        blocks.append(
            f'<div class="composition-block origin-{method}" '
            f'title="{label}: {count} ({percentage:.0f}%)">'
            f'<span class="composition-label">{ORIGIN_SYMBOLS[method]} · '
            f"{label}</span>"
            f'<span class="composition-share">{count} ({percentage:.0f}%)</span>'
            "</div>"
        )
    return (
        '<div class="story-panel">'
        '<div class="story-copy">'
        f"<p>{html.escape(summary)}</p>"
        f'<span class="sidebar-index">Generation {snapshot.generation} / what changed</span>'
        "</div>"
        f'<div class="composition-strip">{"".join(blocks)}</div>'
        "</div>"
    )


def measurement_strip(
    snapshot: Any, result: Any, visible_count: int, *, compact: bool = False
) -> str:
    generation = f"{snapshot.generation} / {result.generations}"
    members = f"{visible_count} / {result.config.population_size}"
    fitness_precision = 4 if result.problem_name == "3D peak finder" else 0
    compact_class = " compact-measurements" if compact else ""
    return (
        f'<div class="measurement-strip{compact_class}" data-generation="{generation}" '
        f'data-members="{members}" aria-label="Supporting measurements">'
        '<div class="measurement-item"><span class="measurement-label">Generation</span>'
        f'<span class="measurement-value">{generation}</span></div>'
        '<div class="measurement-item"><span class="measurement-label">Best fitness</span>'
        f'<span class="measurement-value">{snapshot.best_fitness:.{fitness_precision}f}</span></div>'
        '<div class="measurement-item"><span class="measurement-label">Average fitness</span>'
        f'<span class="measurement-value">{snapshot.average_fitness:.{fitness_precision}f}</span></div>'
        '<div class="measurement-item"><span class="measurement-label">Members shown</span>'
        f'<span class="measurement-value">{members}</span></div>'
        "</div>"
    )


def compact_fitness_chart(
    result: Any,
    generation: int,
    maximum_fitness: float,
    minimum_fitness: float = 0.0,
    *,
    workspace: bool = False,
    reference_fitness: float | None = None,
) -> str:
    history = result.history[: generation + 1]
    width = 760
    height = 280
    plot_left = 48
    plot_right = width - 12
    plot_top = 8
    plot_bottom = height - 32
    x_range = max(1, result.generations)
    y_floor = float(minimum_fitness)
    y_ceiling = max(y_floor + 0.01, float(maximum_fitness))
    y_span = y_ceiling - y_floor

    def y_position(value: float) -> float:
        clamped = min(y_ceiling, max(y_floor, value))
        return plot_top + (1 - (clamped - y_floor) / y_span) * (
            plot_bottom - plot_top
        )

    def point(snapshot: Any, value: float) -> tuple[float, float]:
        x = plot_left + snapshot.generation / x_range * (plot_right - plot_left)
        return x, y_position(value)

    def axis_score_label(value: float) -> str:
        return f"{value:.0f}" if y_span > 5 else f"{value:.2f}"

    def series_score_label(value: float) -> str:
        return f"{value:.0f}" if y_span > 5 else f"{value:.4f}"

    workspace_class = " workspace-fitness-panel" if workspace else ""

    best_points = " ".join(
        f"{x:.1f},{y:.1f}"
        for snapshot in history
        for x, y in [point(snapshot, snapshot.best_fitness)]
    )
    average_points = " ".join(
        f"{x:.1f},{y:.1f}"
        for snapshot in history
        for x, y in [point(snapshot, snapshot.average_fitness)]
    )
    latest_x, latest_y = point(history[-1], history[-1].best_fitness)
    grid_lines = "".join(
        f'<line x1="{plot_left}" y1="{y}" x2="{plot_right}" y2="{y}" '
        'stroke="#d6cdbd" stroke-width="1" />'
        for y in (plot_top, (plot_top + plot_bottom) / 2, plot_bottom)
    )
    axes = (
        f'<line x1="{plot_left}" y1="{plot_top}" x2="{plot_left}" '
        f'y2="{plot_bottom}" stroke="{CHARCOAL}" stroke-width="1.5" />'
        f'<line x1="{plot_left}" y1="{plot_bottom}" x2="{plot_right}" '
        f'y2="{plot_bottom}" stroke="{CHARCOAL}" stroke-width="1.5" />'
        f'<text class="chart-tick" x="{plot_left - 8}" y="{plot_top + 4}" '
        f'text-anchor="end">{axis_score_label(y_ceiling)}</text>'
        f'<text class="chart-tick" x="{plot_left - 8}" y="{plot_bottom + 4}" '
        f'text-anchor="end">{axis_score_label(y_floor)}</text>'
        f'<text class="chart-tick" x="{plot_left}" y="{plot_bottom + 14}" '
        'text-anchor="middle">0</text>'
        f'<text class="chart-tick" x="{plot_right}" y="{plot_bottom + 14}" '
        f'text-anchor="middle">{result.generations}</text>'
        f'<text class="chart-axis x-axis-label" x="{(plot_left + plot_right) / 2}" '
        f'y="{height - 2}" text-anchor="middle">Generation</text>'
        f'<text class="chart-axis y-axis-label" x="12" '
        f'y="{(plot_top + plot_bottom) / 2}" text-anchor="middle" '
        f'transform="rotate(-90 12 {(plot_top + plot_bottom) / 2})">Fitness</text>'
    )
    reference_markup = ""
    goal_band_markup = ""
    reference_aria = ""
    if reference_fitness is not None:
        reference_y = y_position(reference_fitness)
        reference_label_y = max(plot_top + 2, reference_y - 5)
        reference_markup = (
            f'<line x1="{plot_left}" y1="{reference_y:.1f}" '
            f'x2="{plot_right}" y2="{reference_y:.1f}" stroke="{CHARCOAL}" '
            'stroke-width="1.5" stroke-dasharray="6 5" />'
            f'<text class="chart-reference" x="{plot_right - 8}" '
            f'y="{reference_label_y:.1f}" text-anchor="end">'
            f"REFERENCE PEAK {reference_fitness:.4f}</text>"
        )
        target_fitness = result.config.target_fitness
        if target_fitness is not None and target_fitness < reference_fitness:
            goal_y = y_position(target_fitness)
            goal_percentage = 100 * target_fitness / reference_fitness
            goal_label = f"{goal_percentage:.2f}".rstrip("0").rstrip(".")
            band_y = min(reference_y, goal_y)
            band_height = max(1.0, abs(goal_y - reference_y))
            goal_band_markup = (
                f'<rect x="{plot_left}" y="{band_y:.1f}" '
                f'width="{plot_right - plot_left}" height="{band_height:.1f}" '
                f'fill="{MINT}" opacity="0.28">'
                f"<title>Accepted peak range: {goal_label}% or better</title></rect>"
                f'<line x1="{plot_left}" y1="{goal_y:.1f}" '
                f'x2="{plot_right}" y2="{goal_y:.1f}" stroke="#3f6658" '
                'stroke-width="1.5" stroke-dasharray="3 3" />'
                f'<text class="chart-goal" x="{plot_right - 8}" '
                f'y="{min(plot_bottom - 3, goal_y + 12):.1f}" text-anchor="end">'
                f"GOAL ≥ {goal_label}% OF PEAK</text>"
            )
            reference_aria = (
                f"; the shaded band accepts {goal_label}% of the peak or better"
            )
    return (
        f'<div class="fitness-panel{workspace_class}">'
        '<div class="fitness-legend"><span>Fitness history</span>'
        f'<span style="color:{CORAL}">Best '
        f"{series_score_label(history[-1].best_fitness)}</span>"
        '<span style="color:#617b98" title="Includes mutations and random newcomers">'
        f"Average {series_score_label(history[-1].average_fitness)} · "
        "exploration included</span></div>"
        f'<svg viewBox="0 0 {width} {height}" preserveAspectRatio="xMidYMid meet" '
        'role="img" aria-label="Best and population-average fitness through the visible '
        f'generation; the dashed line marks the reference peak{reference_aria}">'
        f"{goal_band_markup}{grid_lines}{axes}{reference_markup}"
        f'<polyline points="{average_points}" fill="none" stroke="{BLUE}" '
        'stroke-width="3" vector-effect="non-scaling-stroke" />'
        f'<polyline points="{best_points}" fill="none" stroke="{CORAL}" '
        'stroke-width="3" vector-effect="non-scaling-stroke" />'
        f'<circle cx="{latest_x:.1f}" cy="{latest_y:.1f}" r="4" '
        f'fill="{CORAL}" stroke="{CHARCOAL}" stroke-width="1.5" />'
        "</svg></div>"
    )


def render_phrase_population(
    problem: PhraseProblem,
    visible_population: list[tuple[int, str, float, str, tuple[int, ...]]],
    *,
    expanded: bool,
) -> None:
    st.markdown(
        '<div class="stage-heading">'
        '<div class="section-label">Main stage / evolving population samples</div>'
        '<div class="stage-hint">WATCH THE ROWS TOGETHER / '
        "underline = correct character · fill + badge = how that member was made"
        "</div></div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        phrase_population_register(
            visible_population,
            problem.target,
            expanded=expanded,
        ),
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def landscape_surface(
    lower_bound: float,
    upper_bound: float,
    mutation_scale: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return landscape_surface_region(
        lower_bound,
        upper_bound,
        lower_bound,
        upper_bound,
        lower_bound,
        upper_bound,
        mutation_scale,
        seed,
    )


@st.cache_data(show_spinner=False)
def landscape_surface_region(
    x_lower: float,
    x_upper: float,
    y_lower: float,
    y_upper: float,
    problem_lower_bound: float,
    problem_upper_bound: float,
    mutation_scale: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    problem = make_landscape_problem(
        lower_bound=problem_lower_bound,
        upper_bound=problem_upper_bound,
        mutation_scale=mutation_scale,
        seed=seed,
    )
    x_axis = np.linspace(x_lower, x_upper, 72)
    y_axis = np.linspace(y_lower, y_upper, 72)
    x_grid, y_grid = np.meshgrid(x_axis, y_axis)
    z_grid = np.array(
        [
            [problem.fitness((float(x), float(y))) for x in x_axis]
            for y in y_axis
        ]
    )
    return x_grid, y_grid, z_grid


def analysis_details(
    problem: PhraseProblem | LandscapeProblem,
    result_key: str,
) -> tuple[float, float, str]:
    if result_key == "Phrase":
        return (
            0.0,
            problem.maximum_fitness,
            f"target {problem.target!r}",
        )
    _, _, z_grid = landscape_surface(
        problem.lower_bound,
        problem.upper_bound,
        problem.mutation_scale,
        landscape_problem_seed(problem),
    )
    return (
        float(np.min(z_grid)) - 0.05,
        problem.reference_peak_fitness + 0.05,
        f"reference peak {problem.reference_peak_fitness:.4f}",
    )


def landscape_frame_data(
    visible_population: list[
        tuple[int, tuple[float, float], float, str, tuple[int, ...]]
    ],
    path: list[Any],
) -> list[dict[str, list[Any]]]:
    traces: list[dict[str, list[Any]]] = []
    for method in ORIGIN_LABELS:
        members = [member for member in visible_population if member[3] == method]
        traces.append(
            {
                "x": [point[0] for _, point, _, _, _ in members],
                "y": [point[1] for _, point, _, _, _ in members],
                "z": [fitness + 0.025 for _, _, fitness, _, _ in members],
                "text": [
                    f"rank={rank}<br>origin={ORIGIN_LABELS[method]}<br>"
                    f"fitness={fitness:.4f}"
                    for rank, _, fitness, _, _ in members
                ],
            }
        )
    traces.append(
        {
            "x": [item.best_genome[0] for item in path],
            "y": [item.best_genome[1] for item in path],
            "z": [item.best_fitness + 0.04 for item in path],
            "text": [
                f"generation={item.generation}<br>fitness={item.best_fitness:.4f}"
                for item in path
            ],
        }
    )
    return traces


def centered_landscape_range(
    center: float,
    lower_bound: float,
    upper_bound: float,
    span: float,
) -> tuple[float, float]:
    lower = center - span / 2
    upper = center + span / 2
    if lower < lower_bound:
        upper += lower_bound - lower
        lower = lower_bound
    if upper > upper_bound:
        lower -= upper - upper_bound
        upper = upper_bound
    return max(lower_bound, lower), min(upper_bound, upper)


def landscape_detail_ranges(
    problem: LandscapeProblem,
    top_population: list[
        tuple[int, tuple[float, float], float, str, tuple[int, ...]]
    ],
) -> tuple[tuple[float, float], tuple[float, float]]:
    full_span = problem.upper_bound - problem.lower_bound
    detail_span = min(
        full_span,
        max(4 * problem.mutation_scale, 0.22 * full_span),
    )
    leader_x, leader_y = top_population[0][1]
    return (
        centered_landscape_range(
            leader_x,
            problem.lower_bound,
            problem.upper_bound,
            detail_span,
        ),
        centered_landscape_range(
            leader_y,
            problem.lower_bound,
            problem.upper_bound,
            detail_span,
        ),
    )


def add_landscape_panel(
    figure: go.Figure,
    *,
    column: int,
    panel_label: str,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    z_grid: np.ndarray,
    frame_data: list[dict[str, list[Any]]],
    marker_size: int,
) -> None:
    figure.add_trace(
        go.Surface(
            x=x_grid,
            y=y_grid,
            z=z_grid,
            coloraxis="coloraxis",
            opacity=0.88,
            hovertemplate=(
                f"<b>{panel_label}</b><br>x=%{{x:.3f}}<br>y=%{{y:.3f}}<br>"
                "fitness=%{z:.4f}<extra></extra>"
            ),
        ),
        row=1,
        col=column,
    )
    for method, trace_data in zip(ORIGIN_LABELS, frame_data[:-1], strict=True):
        figure.add_trace(
            go.Scatter3d(
                x=trace_data["x"],
                y=trace_data["y"],
                z=trace_data["z"],
                mode="markers",
                marker={
                    "size": marker_size,
                    "color": LANDSCAPE_ORIGIN_COLORS[method],
                    "symbol": PLOTLY_ORIGIN_SYMBOLS[method],
                    "line": {"color": CHARCOAL, "width": 1},
                    "opacity": 0.95,
                },
                name=f"{ORIGIN_SYMBOLS[method]} · {ORIGIN_LABELS[method]}",
                text=trace_data["text"],
                hovertemplate=(
                    "x=%{x:.3f}<br>y=%{y:.3f}<br>%{text}<extra></extra>"
                ),
                showlegend=False,
            ),
            row=1,
            col=column,
        )

    path_trace_data = frame_data[-1]
    figure.add_trace(
        go.Scatter3d(
            x=path_trace_data["x"],
            y=path_trace_data["y"],
            z=path_trace_data["z"],
            mode="lines+markers",
            line={"color": CHARCOAL, "width": 6},
            marker={
                "color": YELLOW,
                "size": max(4, marker_size - 2),
                "symbol": "square",
                "line": {"color": CHARCOAL, "width": 1},
            },
            name="best path",
            text=path_trace_data["text"],
            hovertemplate="%{text}<extra></extra>",
            showlegend=False,
        ),
        row=1,
        col=column,
    )


def landscape_axis(title: str, bounds: tuple[float, float]) -> dict[str, Any]:
    return {
        "title": {"text": title, "font": {"size": 11}},
        "gridcolor": WARM_GRAY,
        "range": list(bounds),
        "showbackground": True,
        "backgroundcolor": PAPER,
        "tickfont": {"size": 9},
        "nticks": 5,
    }


def landscape_scene(
    *,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_range: tuple[float, float],
    domain_x: tuple[float, float],
    uirevision: str,
    detail: bool,
    camera_eye: tuple[float, float, float],
) -> dict[str, Any]:
    return {
        "bgcolor": PAPER,
        "domain": {"x": list(domain_x), "y": [0.03, 0.96]},
        "xaxis": landscape_axis("x gene", x_range),
        "yaxis": landscape_axis("y gene", y_range),
        "zaxis": landscape_axis("fitness", z_range),
        "aspectmode": "manual",
        "aspectratio": {
            "x": 1.08,
            "y": 1.08,
            "z": 0.78 if detail else 0.64,
        },
        "camera": {
            "center": {"x": 0.0, "y": 0.0, "z": -0.22},
            "eye": {"x": camera_eye[0], "y": camera_eye[1], "z": camera_eye[2]},
        },
        "uirevision": uirevision,
    }


def landscape_camera_eye(problem: LandscapeProblem) -> tuple[float, float, float]:
    """Look across the seeded ridge so its full length is visible initially."""
    ridge_nodes = getattr(problem, "_ridge_nodes", ())
    if len(ridge_nodes) < 2:
        return (1.4, -1.55, 1.0)
    delta_x = ridge_nodes[-1][0] - ridge_nodes[0][0]
    delta_y = ridge_nodes[-1][1] - ridge_nodes[0][1]
    ridge_length = math.hypot(delta_x, delta_y)
    if ridge_length == 0:
        return (1.4, -1.55, 1.0)
    horizontal_distance = 2.05
    return (
        -delta_y / ridge_length * horizontal_distance,
        delta_x / ridge_length * horizontal_distance,
        1.0,
    )


def render_landscape(
    result: Any,
    problem: LandscapeProblem,
    generation: int,
    plot_key: str,
    visible_population: list[
        tuple[int, tuple[float, float], float, str, tuple[int, ...]]
    ],
    top_population: list[
        tuple[int, tuple[float, float], float, str, tuple[int, ...]]
    ],
) -> dict[str, Any]:
    x_grid, y_grid, z_grid = landscape_surface(
        problem.lower_bound,
        problem.upper_bound,
        problem.mutation_scale,
        landscape_problem_seed(problem, result.config.seed),
    )
    detail_x_range, detail_y_range = landscape_detail_ranges(problem, top_population)
    _, _, detail_z_grid = landscape_surface_region(
        *detail_x_range,
        *detail_y_range,
        problem.lower_bound,
        problem.upper_bound,
        problem.mutation_scale,
        landscape_problem_seed(problem, result.config.seed),
    )
    base_global_population = ranked_population(
        result.history[0], len(visible_population)
    )
    base_top_population = ranked_population(result.history[0], len(top_population))
    base_detail_x_range, base_detail_y_range = landscape_detail_ranges(
        problem, base_top_population
    )
    _, _, base_detail_z_grid = landscape_surface_region(
        *base_detail_x_range,
        *base_detail_y_range,
        problem.lower_bound,
        problem.upper_bound,
        problem.mutation_scale,
        landscape_problem_seed(problem, result.config.seed),
    )
    base_global_data = landscape_frame_data(
        base_global_population, result.history[:1]
    )
    base_detail_data = landscape_frame_data(base_top_population, result.history[:1])
    current_global_data = landscape_frame_data(
        visible_population, result.history[: generation + 1]
    )
    current_detail_data = landscape_frame_data(
        top_population, result.history[: generation + 1]
    )
    z_min = float(np.min(z_grid))
    z_max = float(np.max(z_grid))
    detail_z_min = float(np.min(detail_z_grid))
    detail_z_max = float(np.max(detail_z_grid))
    camera_eye = landscape_camera_eye(problem)
    figure = make_subplots(
        rows=1,
        cols=2,
        specs=[[{"type": "surface"}, {"type": "surface"}]],
        horizontal_spacing=0.035,
        subplot_titles=("GLOBAL LANDSCAPE", "TOP PERFORMERS · 4.5× ZOOM"),
    )
    add_landscape_panel(
        figure,
        column=1,
        panel_label="Global landscape",
        x_grid=x_grid,
        y_grid=y_grid,
        z_grid=z_grid,
        frame_data=base_global_data,
        marker_size=5,
    )
    add_landscape_panel(
        figure,
        column=2,
        panel_label="Leader detail",
        x_grid=x_grid,
        y_grid=y_grid,
        z_grid=z_grid,
        frame_data=base_detail_data,
        marker_size=7,
    )
    figure.update_layout(
        height=470,
        paper_bgcolor=PAPER,
        font={
            "color": CHARCOAL,
            "family": "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace",
        },
        margin={"l": 0, "r": 68, "t": 34, "b": 4},
        showlegend=False,
        uirevision=plot_key,
        coloraxis={
            "cmin": z_min,
            "cmax": z_max,
            "colorscale": LANDSCAPE_COLORSCALE,
            "colorbar": {
                "bgcolor": PAPER,
                "bordercolor": CHARCOAL,
                "borderwidth": 1,
                "len": 0.66,
                "outlinecolor": CHARCOAL,
                "thickness": 15,
                "tickfont": {"size": 10},
                "tickformat": ".2f",
                "title": {"text": "FITNESS", "side": "top", "font": {"size": 10}},
                "x": 1.01,
                "xanchor": "left",
                "y": 0.52,
            },
        },
        scene=landscape_scene(
            x_range=(problem.lower_bound, problem.upper_bound),
            y_range=(problem.lower_bound, problem.upper_bound),
            z_range=(z_min, z_max + 0.08),
            domain_x=(0.0, 0.47),
            uirevision=f"{plot_key}_global",
            detail=False,
            camera_eye=camera_eye,
        ),
        scene2=landscape_scene(
            x_range=base_detail_x_range,
            y_range=base_detail_y_range,
            z_range=(
                float(np.min(base_detail_z_grid)) - 0.02,
                float(np.max(base_detail_z_grid)) + 0.08,
            ),
            domain_x=(0.49, 0.96),
            uirevision=f"{plot_key}_detail",
            detail=True,
            camera_eye=camera_eye,
        ),
    )
    figure.update_annotations(
        font={"color": CHARCOAL, "size": 11},
        y=1.0,
        yanchor="bottom",
    )

    st.markdown(
        '<div class="stage-heading">'
        '<div class="section-label">Main stage / population on the fitness field</div>'
        '<div class="stage-hint">LEFT / full field · RIGHT / top performers · '
        "CTRL + SCROLL / zoom · DRAG / rotate · WASD + ARROWS / pan"
        "</div></div>",
        unsafe_allow_html=True,
    )
    with st.container(key=f"landscape_stage_{plot_key}"):
        st.markdown(landscape_legend(), unsafe_allow_html=True)
        st.plotly_chart(
            figure,
            width="stretch",
            key=f"{plot_key}_fitness_field",
            config={
                "displayModeBar": False,
                "responsive": True,
                "scrollZoom": False,
            },
        )
        install_landscape_camera_controls(plot_key)
    return {
        "traces": current_global_data + current_detail_data,
        "detail_ranges": {
            "x": list(detail_x_range),
            "y": list(detail_y_range),
            "z": [detail_z_min - 0.02, detail_z_max + 0.08],
        },
    }


def set_playback_position(
    generation_key: str,
    playing_key: str,
    generation: int,
) -> None:
    st.session_state[generation_key] = generation
    st.session_state[playing_key] = False


def restart_playback(generation_key: str, playing_key: str) -> None:
    st.session_state[generation_key] = 0
    st.session_state[playing_key] = True


def step_playback(
    generation_key: str,
    playing_key: str,
    delta: int,
    maximum: int,
) -> None:
    current = int(st.session_state.get(generation_key, 0))
    set_playback_position(
        generation_key,
        playing_key,
        min(maximum, max(0, current + delta)),
    )


def toggle_playback(
    generation_key: str,
    playing_key: str,
    maximum: int,
) -> None:
    is_playing = bool(st.session_state.get(playing_key, False))
    if is_playing:
        st.session_state[playing_key] = False
        return
    if int(st.session_state.get(generation_key, 0)) >= maximum:
        st.session_state[generation_key] = 0
    st.session_state[playing_key] = True


def advance_playback(
    generation_key: str,
    playing_key: str,
    maximum: int,
) -> None:
    if not st.session_state.get(playing_key, False):
        return
    generation = min(
        maximum,
        int(st.session_state.get(generation_key, 0)) + 1,
    )
    st.session_state[generation_key] = generation
    if generation >= maximum:
        st.session_state[playing_key] = False


def reset_slider_value(slider_key: str, default_value: int) -> None:
    st.session_state[slider_key] = default_value


def adjust_percentage_slider(
    slider_key: str,
    delta: int,
    minimum: int,
    maximum: int,
) -> None:
    current = int(st.session_state.get(slider_key, minimum))
    st.session_state[slider_key] = min(maximum, max(minimum, current + delta))


def install_mix_slider_controls() -> None:
    controls = [
        {
            "slider": f".st-key-{slider_key} [data-testid='stSlider']",
            "decrement": f".st-key-{slider_key}_wheel_decrement button",
            "increment": f".st-key-{slider_key}_wheel_increment button",
            "reset": f".st-key-{slider_key}_double_click_reset button",
        }
        for slider_key, _, _, _ in GENERATION_MIX_SLIDERS
    ]
    st.html(
        f"""
        <script>
        (() => {{
            const host = window;
            const doc = document;
            const wheelOptions = {{capture: true, passive: false}};
            if (host.__gaMixSliderWheelHandler) {{
                doc.removeEventListener(
                    "wheel", host.__gaMixSliderWheelHandler, wheelOptions
                );
            }}
            if (host.__gaMixSliderDoubleClickHandler) {{
                doc.removeEventListener(
                    "dblclick", host.__gaMixSliderDoubleClickHandler
                );
            }}
            const controls = {json.dumps(controls, separators=(",", ":"))};
            const matchingControl = (target) => {{
                if (!target || typeof target.closest !== "function") return null;
                return controls.find((item) => target.closest(item.slider)) || null;
            }};
            const enabledSlider = (target, control) => {{
                const slider = control && target.closest(control.slider);
                const thumb = slider && slider.querySelector(
                    'input[type="range"], [role="slider"]'
                );
                return Boolean(
                    thumb && thumb.getAttribute("aria-disabled") !== "true"
                );
            }};
            const wheelHandler = (event) => {{
                if (
                    !event.shiftKey || event.ctrlKey || event.metaKey || event.altKey
                ) return;
                const target = event.target;
                const control = matchingControl(target);
                if (!control || !enabledSlider(target, control)) return;
                const wheelDelta = event.deltaY || event.deltaX;
                if (!wheelDelta) return;
                const buttonSelector = wheelDelta < 0
                    ? control.increment
                    : control.decrement;
                const button = doc.querySelector(buttonSelector);
                if (!button || button.disabled) return;
                event.preventDefault();
                event.stopImmediatePropagation();
                button.click();
            }};
            const doubleClickHandler = (event) => {{
                const target = event.target;
                const control = matchingControl(target);
                if (!control || !enabledSlider(target, control)) return;
                const button = doc.querySelector(control.reset);
                if (!button || button.disabled) return;
                event.preventDefault();
                event.stopImmediatePropagation();
                button.click();
            }};
            host.__gaMixSliderWheelHandler = wheelHandler;
            host.__gaMixSliderDoubleClickHandler = doubleClickHandler;
            doc.addEventListener("wheel", wheelHandler, wheelOptions);
            doc.addEventListener("dblclick", doubleClickHandler);
        }})();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def install_landscape_reselection_control(button_key: str) -> None:
    """Handle landscape reselection and release pointer focus from mode tabs."""
    st.html(
        f"""
        <script>
        (() => {{
            const host = window;
            const doc = document;
            if (host.__gaLandscapeReselectPointerHandler) {{
                doc.removeEventListener(
                    "pointerdown",
                    host.__gaLandscapeReselectPointerHandler,
                    true
                );
            }}
            if (host.__gaLandscapeReselectClickHandler) {{
                doc.removeEventListener(
                    "click",
                    host.__gaLandscapeReselectClickHandler,
                    true
                );
            }}
            let shouldRequestRun = false;
            let shouldReleaseModeFocus = false;
            const modeOption = (target) => {{
                if (!target || typeof target.closest !== "function") return null;
                return target.closest('[role="radiogroup"] label');
            }};
            const landscapeOption = (target) => {{
                const option = modeOption(target);
                if (!option || !option.textContent.includes("3D landscape")) return null;
                return option;
            }};
            const onPointerDown = (event) => {{
                shouldReleaseModeFocus = Boolean(modeOption(event.target));
                const option = landscapeOption(event.target);
                const input = option && option.querySelector('input[type="radio"]');
                shouldRequestRun = Boolean(input && input.checked);
            }};
            const onClick = (event) => {{
                const selectedOption = modeOption(event.target);
                if (!selectedOption) return;
                if (shouldReleaseModeFocus) {{
                    shouldReleaseModeFocus = false;
                    const input = selectedOption.querySelector('input[type="radio"]');
                    const releaseFocus = () => {{
                        if (input && typeof input.blur === "function") input.blur();
                    }};
                    releaseFocus();
                    host.setTimeout(releaseFocus, 0);
                }}
                const option = landscapeOption(event.target);
                if (!option || !shouldRequestRun) {{
                    shouldRequestRun = false;
                    return;
                }}
                shouldRequestRun = false;
                const button = doc.querySelector(
                    ".st-key-{button_key} button"
                );
                if (button && !button.disabled) button.click();
            }};
            host.__gaLandscapeReselectPointerHandler = onPointerDown;
            host.__gaLandscapeReselectClickHandler = onClick;
            doc.addEventListener("pointerdown", onPointerDown, true);
            doc.addEventListener("click", onClick, true);
        }})();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def install_control_shortcuts(top_x_key: str, reset_top_x_key: str) -> None:
    st.html(
        r"""
        <script>
        (() => {
            const host = window;
            const doc = document;
            if (host.__gaKeyboardHandler) {
                doc.removeEventListener("keydown", host.__gaKeyboardHandler);
            }
            const buttonWith = (text) => Array.from(doc.querySelectorAll("button"))
                .find((button) => button.textContent.replace(/\s+/g, " ").trim().includes(text));
            const handler = (event) => {
                const target = event.target;
                const isEditing = target && Boolean(target.closest(
                    "input, textarea, select, button, [role='slider'], " +
                    "[role='radio'], [role='checkbox'], [contenteditable='true']"
                ));
                if (isEditing || event.ctrlKey || event.metaKey || event.altKey || event.repeat) {
                    return;
                }
                let button = null;
                if (event.key === "Enter") {
                    button = buttonWith("Start");
                } else if (event.code === "Space") {
                    button = buttonWith("Pause") || buttonWith("Play");
                } else {
                    const paused = Boolean(buttonWith("Play"));
                    const key = event.key.toLowerCase();
                    if (event.shiftKey && key === "q") {
                        button = buttonWith("Start");
                    } else if (event.shiftKey && key === "e") {
                        button = buttonWith("End");
                    } else if (paused && key === "q") {
                        button = buttonWith("− Step");
                    } else if (paused && key === "e") {
                        button = buttonWith("+ Step");
                    }
                }
                if (button && !button.disabled) {
                    event.preventDefault();
                    button.click();
                }
            };
            host.__gaKeyboardHandler = handler;
            doc.addEventListener("keydown", handler);

            if (host.__gaConfigurePauseHandler) {
                doc.removeEventListener(
                    "pointerdown", host.__gaConfigurePauseHandler, true
                );
            }
            const cancelScheduledPlayback = (event) => {
                const target = event.target;
                if (
                    !target || typeof target.closest !== "function" ||
                    !target.closest(".st-key-configure_button button")
                ) return;
                if (host.__gaAnimationTimer) {
                    host.clearTimeout(host.__gaAnimationTimer);
                    host.__gaAnimationTimer = null;
                }
            };
            host.__gaConfigurePauseHandler = cancelScheduledPlayback;
            doc.addEventListener("pointerdown", cancelScheduledPlayback, true);

            if (host.__gaTopXDoubleClickHandler) {
                doc.removeEventListener("dblclick", host.__gaTopXDoubleClickHandler);
            }
            const resetTopX = (event) => {
                const target = event.target;
                if (!target || !target.closest("__TOP_X_SLIDER_SELECTOR__")) return;
                const resetButton = doc.querySelector("__RESET_TOP_X_SELECTOR__");
                if (resetButton && !resetButton.disabled) resetButton.click();
            };
            host.__gaTopXDoubleClickHandler = resetTopX;
            doc.addEventListener("dblclick", resetTopX);
        })();
        </script>
        """
        .replace(
            "__TOP_X_SLIDER_SELECTOR__",
            f".st-key-{top_x_key} [data-testid='stSlider']",
        )
        .replace(
            "__RESET_TOP_X_SELECTOR__",
            f".st-key-{reset_top_x_key} button",
        ),
        unsafe_allow_javascript=True,
    )


def render_landscape_frame_data(
    plot_key: str, frame_data: dict[str, Any]
) -> None:
    payload = html.escape(json.dumps(frame_data, separators=(",", ":")))
    st.markdown(
        f'<div id="{plot_key}_landscape_frame_data" hidden>{payload}</div>',
        unsafe_allow_html=True,
    )


def install_landscape_camera_controls(plot_key: str) -> None:
    selector = f".st-key-{plot_key}_fitness_field .js-plotly-plot"
    st.html(
        f"""
        <script>
        (() => {{
            const controllerKey = "__gaLandscapeCameraController";
            const previous = window[controllerKey];
            if (previous && previous.cleanup) previous.cleanup();

            let attempts = 0;
            const attach = () => {{
                const chart = document.querySelector({json.dumps(selector)});
                if ((!chart || !window.Plotly) && attempts++ < 40) {{
                    window.setTimeout(attach, 25);
                    return;
                }}
                if (!chart || !window.Plotly) return;

                let hovered = false;
                let focused = false;
                let activeScene = "scene";
                const liveCameras = {{}};
                const copyVector = (vector, fallback) => ({{
                    x: vector && Number.isFinite(vector.x) ? vector.x : fallback.x,
                    y: vector && Number.isFinite(vector.y) ? vector.y : fallback.y,
                    z: vector && Number.isFinite(vector.z) ? vector.z : fallback.z,
                }});
                const copyCamera = (camera) => ({{
                    ...camera,
                    center: copyVector(camera && camera.center, {{x: 0, y: 0, z: 0}}),
                    eye: copyVector(camera && camera.eye, {{x: 1.4, y: -1.55, z: 1.0}}),
                    up: copyVector(camera && camera.up, {{x: 0, y: 0, z: 1}}),
                }});
                const rememberCamera = (sceneName, camera) => {{
                    if (camera) liveCameras[sceneName] = copyCamera(camera);
                }};
                const onRelayout = (update) => {{
                    rememberCamera("scene", update && update["scene.camera"]);
                    rememberCamera("scene2", update && update["scene2.camera"]);
                }};
                const currentCamera = (sceneName) => {{
                    if (liveCameras[sceneName]) return copyCamera(liveCameras[sceneName]);
                    const fullScene = chart._fullLayout && chart._fullLayout[sceneName];
                    if (fullScene && fullScene.camera) return copyCamera(fullScene.camera);
                    const sceneLayout = chart.layout && chart.layout[sceneName];
                    return copyCamera(sceneLayout && sceneLayout.camera);
                }};
                const subtract = (left, right) => ({{
                    x: left.x - right.x,
                    y: left.y - right.y,
                    z: left.z - right.z,
                }});
                const cross = (left, right) => ({{
                    x: left.y * right.z - left.z * right.y,
                    y: left.z * right.x - left.x * right.z,
                    z: left.x * right.y - left.y * right.x,
                }});
                const normalize = (vector, fallback) => {{
                    const length = Math.hypot(vector.x, vector.y, vector.z);
                    if (length < 1e-9) return fallback;
                    return {{
                        x: vector.x / length,
                        y: vector.y / length,
                        z: vector.z / length,
                    }};
                }};
                const shifted = (vector, right, up, horizontal, vertical, step) => ({{
                    x: vector.x + step * (horizontal * right.x + vertical * up.x),
                    y: vector.y + step * (horizontal * right.y + vertical * up.y),
                    z: vector.z + step * (horizontal * right.z + vertical * up.z),
                }});
                const selectScene = (event) => {{
                    const bounds = chart.getBoundingClientRect();
                    activeScene = event.clientX < bounds.left + bounds.width * 0.49
                        ? "scene"
                        : "scene2";
                }};
                const onPointerEnter = (event) => {{
                    hovered = true;
                    selectScene(event);
                }};
                const onPointerMove = (event) => selectScene(event);
                const onPointerLeave = () => {{ hovered = false; }};
                const onPointerDown = (event) => {{
                    selectScene(event);
                    chart.focus({{preventScroll: true}});
                }};
                const onWheel = (event) => {{
                    if (!event.ctrlKey) return;
                    selectScene(event);
                    const camera = currentCamera(activeScene);
                    const offset = subtract(camera.eye, camera.center);
                    const viewingDistance = Math.max(
                        0.05,
                        Math.hypot(offset.x, offset.y, offset.z)
                    );
                    const wheelDelta = Math.max(-80, Math.min(80, event.deltaY));
                    const requestedDistance = viewingDistance * Math.exp(
                        wheelDelta * 0.0025
                    );
                    const nextDistance = Math.max(0.12, Math.min(20, requestedDistance));
                    const scale = nextDistance / viewingDistance;
                    const nextCamera = {{
                        ...camera,
                        eye: {{
                            x: camera.center.x + offset.x * scale,
                            y: camera.center.y + offset.y * scale,
                            z: camera.center.z + offset.z * scale,
                        }},
                    }};

                    event.preventDefault();
                    event.stopImmediatePropagation();
                    rememberCamera(activeScene, nextCamera);
                    window.Plotly.relayout(chart, {{
                        [`${{activeScene}}.camera`]: nextCamera,
                    }});
                }};
                const onFocus = () => {{ focused = true; }};
                const onBlur = () => {{ focused = false; }};
                const onKeyDown = (event) => {{
                    if ((!hovered && !focused) || event.ctrlKey || event.metaKey || event.altKey) {{
                        return;
                    }}
                    const key = event.key.toLowerCase();
                    const horizontal = key === "a" || event.key === "ArrowLeft"
                        ? -1
                        : key === "d" || event.key === "ArrowRight"
                            ? 1
                            : 0;
                    const vertical = key === "w" || event.key === "ArrowUp"
                        ? 1
                        : key === "s" || event.key === "ArrowDown"
                            ? -1
                            : 0;
                    if (!horizontal && !vertical) return;

                    const camera = currentCamera(activeScene);
                    const forward = normalize(
                        subtract(camera.center, camera.eye),
                        {{x: 0, y: 0, z: -1}}
                    );
                    const right = normalize(
                        cross(forward, camera.up),
                        {{x: 1, y: 0, z: 0}}
                    );
                    const screenUp = normalize(
                        cross(right, forward),
                        {{x: 0, y: 1, z: 0}}
                    );
                    const viewingDistance = Math.max(
                        0.05,
                        Math.hypot(
                            camera.eye.x - camera.center.x,
                            camera.eye.y - camera.center.y,
                            camera.eye.z - camera.center.z
                        )
                    );
                    const step = viewingDistance * 0.045;
                    const nextCamera = {{
                        ...camera,
                        center: shifted(
                            camera.center, right, screenUp, horizontal, vertical, step
                        ),
                        eye: shifted(
                            camera.eye, right, screenUp, horizontal, vertical, step
                        ),
                    }};

                    event.preventDefault();
                    event.stopImmediatePropagation();
                    rememberCamera(activeScene, nextCamera);
                    window.Plotly.relayout(chart, {{
                        [`${{activeScene}}.camera`]: nextCamera,
                    }});
                }};

                chart.tabIndex = 0;
                chart.setAttribute(
                    "aria-label",
                    "Interactive fitness landscape. Hold Control while scrolling to zoom; use W A S D or arrow keys to pan the active view."
                );
                chart.setAttribute(
                    "aria-keyshortcuts",
                    "W A S D ArrowUp ArrowDown ArrowLeft ArrowRight"
                );
                chart.addEventListener("pointerenter", onPointerEnter);
                chart.addEventListener("pointermove", onPointerMove);
                chart.addEventListener("pointerleave", onPointerLeave);
                chart.addEventListener("pointerdown", onPointerDown);
                const wheelOptions = {{capture: true, passive: false}};
                chart.addEventListener("wheel", onWheel, wheelOptions);
                chart.addEventListener("focus", onFocus);
                chart.addEventListener("blur", onBlur);
                if (typeof chart.on === "function") chart.on("plotly_relayout", onRelayout);
                document.addEventListener("keydown", onKeyDown, true);

                window[controllerKey] = {{
                    cleanup: () => {{
                        chart.removeEventListener("pointerenter", onPointerEnter);
                        chart.removeEventListener("pointermove", onPointerMove);
                        chart.removeEventListener("pointerleave", onPointerLeave);
                        chart.removeEventListener("pointerdown", onPointerDown);
                        chart.removeEventListener("wheel", onWheel, wheelOptions);
                        chart.removeEventListener("focus", onFocus);
                        chart.removeEventListener("blur", onBlur);
                        if (typeof chart.removeListener === "function") {{
                            chart.removeListener("plotly_relayout", onRelayout);
                        }}
                        document.removeEventListener("keydown", onKeyDown, true);
                    }},
                }};
            }};
            window.requestAnimationFrame(attach);
        }})();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def sync_landscape_frame(plot_key: str, generation: int) -> None:
    selector = f".st-key-{plot_key}_fitness_field .js-plotly-plot"
    trace_indices = json.dumps(LANDSCAPE_DYNAMIC_TRACE_INDICES, separators=(",", ":"))
    st.html(
        f"""
        <script>
        (() => {{
            let attempts = 0;
            const applyFrame = () => {{
                const chart = document.querySelector({json.dumps(selector)});
                const source = document.getElementById("{plot_key}_landscape_frame_data");
                if ((!chart || !source || !window.Plotly) && attempts++ < 40) {{
                    window.setTimeout(applyFrame, 25);
                    return;
                }}
                if (!chart || !source || !window.Plotly) return;
                const frame = JSON.parse(source.textContent);
                const traces = frame.traces;
                Promise.all([
                    window.Plotly.restyle(chart, {{
                    x: traces.map((trace) => trace.x),
                    y: traces.map((trace) => trace.y),
                    z: traces.map((trace) => trace.z),
                    text: traces.map((trace) => trace.text),
                    }}, {trace_indices}),
                    window.Plotly.relayout(chart, {{
                        "scene2.xaxis.range": frame.detail_ranges.x,
                        "scene2.yaxis.range": frame.detail_ranges.y,
                        "scene2.zaxis.range": frame.detail_ranges.z,
                    }}),
                ]).then(() => {{
                    chart.dataset.generation = "{generation}";
                }});
            }};
            window.requestAnimationFrame(applyFrame);
        }})();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def schedule_animation_frame(delay_seconds: float, generation: int) -> None:
    delay_ms = int(delay_seconds * 1000)
    st.html(
        f"""
        <script>
        (() => {{
            const scheduledGeneration = {generation};
            if (window.__gaAnimationTimer) window.clearTimeout(window.__gaAnimationTimer);
            window.__gaAnimationTimer = window.setTimeout(() => {{
                const button = Array.from(document.querySelectorAll("button"))
                    .find((item) => item.textContent.includes("Advance animation frame"));
                if (button && !button.disabled && scheduledGeneration >= 0) button.click();
            }}, {delay_ms});
        }})();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


@st.fragment
def render_experiment(
    result_key: str,
    problem: PhraseProblem | LandscapeProblem,
    result: Any,
    run_serial: int,
) -> None:
    prefix = f"playback_{run_serial}"
    generation_key = f"{prefix}_generation"
    playing_key = f"{prefix}_playing"
    speed_key = (
        "playback_landscape_speed"
        if result_key == "3D landscape"
        else "playback_phrase_speed"
    )
    speed_preference_key = f"{speed_key}_preference"
    population_scope_key = f"{prefix}_population_scope"
    top_x_key = f"{prefix}_top_x"
    reset_top_x_key = f"{prefix}_reset_top_x"

    st.session_state.setdefault(generation_key, 0)
    st.session_state.setdefault(playing_key, False)
    default_speed = 1.0 if result_key == "3D landscape" else 2.0
    preferred_speed = st.session_state.get(
        speed_preference_key,
        default_speed,
    )
    if preferred_speed not in PLAYBACK_SPEEDS:
        preferred_speed = default_speed
        st.session_state[speed_preference_key] = preferred_speed
    if st.session_state.get(speed_key) not in PLAYBACK_SPEEDS:
        st.session_state[speed_key] = preferred_speed

    generation = int(st.session_state[generation_key])
    if generation >= result.generations and st.session_state[playing_key]:
        st.session_state[playing_key] = False

    default_population_scope = (
        "All members" if result_key == "3D landscape" else "Top performers"
    )
    population_scope = st.session_state.get(
        population_scope_key, default_population_scope
    )
    visible_count = (
        int(st.session_state.get(top_x_key, min(12, result.config.population_size)))
        if population_scope == "Top performers"
        else result.config.population_size
    )
    snapshot = result.history[generation]

    previous_snapshot = result.history[generation - 1] if generation > 0 else None
    minimum_fitness, maximum_fitness, _ = analysis_details(problem, result_key)
    with st.container(key=f"lower_workbench_{prefix}"):
        inspector, chart = st.columns((1, 1), gap="medium", vertical_alignment="top")
        with inspector, st.container(key=f"inspector_panel_{prefix}"):
            st.markdown(
                generation_story(
                    snapshot,
                    previous_snapshot,
                    result.config.improvement_tolerance,
                ),
                unsafe_allow_html=True,
            )
            with st.container(key=f"compact_controls_{prefix}"):
                with st.container(key=f"playback_console_{prefix}"):
                    st.markdown(
                        '<div class="control-box-label"><span>Timeline</span>'
                        f"<span>Generation {generation} / "
                        f"{result.generations}</span></div>",
                        unsafe_allow_html=True,
                    )

                    if result.generations == 0:
                        generation = 0
                        st.caption("TARGET FOUND IN THE INITIAL POPULATION")
                    else:
                        generation = st.slider(
                            "Timeline",
                            min_value=0,
                            max_value=result.generations,
                            key=generation_key,
                            help="Drag to inspect any recorded generation.",
                            label_visibility="collapsed",
                        )

                    transport = st.columns((1, 1, 1.35, 1, 1), gap="small")
                    transport[0].button(
                        "Start",
                        key=f"{prefix}_start",
                        disabled=generation == 0,
                        width="stretch",
                        on_click=restart_playback,
                        args=(generation_key, playing_key),
                    )
                    transport[1].button(
                        "− Step",
                        key=f"{prefix}_previous",
                        disabled=generation == 0,
                        width="stretch",
                        on_click=step_playback,
                        args=(generation_key, playing_key, -1, result.generations),
                    )
                    play_label = (
                        "Ⅱ Pause" if st.session_state[playing_key] else "▶ Play"
                    )
                    transport[2].button(
                        play_label,
                        key=f"{prefix}_play",
                        type="primary",
                        disabled=result.generations == 0,
                        width="stretch",
                        on_click=toggle_playback,
                        args=(generation_key, playing_key, result.generations),
                    )
                    transport[3].button(
                        "+ Step",
                        key=f"{prefix}_next",
                        disabled=generation == result.generations,
                        width="stretch",
                        on_click=step_playback,
                        args=(generation_key, playing_key, 1, result.generations),
                    )
                    transport[4].button(
                        "End",
                        key=f"{prefix}_end",
                        disabled=generation == result.generations,
                        width="stretch",
                        on_click=set_playback_position,
                        args=(generation_key, playing_key, result.generations),
                    )

                    speed_column, hotkey_column = st.columns(
                        (0.72, 2.28), gap="small", vertical_alignment="center"
                    )
                    with speed_column:
                        st.selectbox(
                            "Playback speed",
                            PLAYBACK_SPEEDS,
                            key=speed_key,
                            format_func=playback_speed_label,
                            on_change=remember_playback_speed,
                            args=(speed_key, speed_preference_key),
                            label_visibility="collapsed",
                            help="Multiplier relative to Normal playback.",
                        )
                    with hotkey_column:
                        st.markdown(
                            '<div class="hotkey-panel">'
                            '<span class="hotkey-item"><kbd>Return / ⇧ Q</kbd> Start</span>'
                            '<span class="hotkey-item"><kbd>Space</kbd> Play/Pause</span>'
                            '<span class="hotkey-item"><kbd>Q / E</kbd> − / + Step</span>'
                            '<span class="hotkey-item"><kbd>⇧ E</kbd> End</span>'
                            "</div>",
                            unsafe_allow_html=True,
                        )

                with st.container(key=f"population_filter_{prefix}"):
                    population_column, top_column = st.columns(
                        (1.45, 1), gap="small", vertical_alignment="center"
                    )
                    with population_column:
                        population_scope = st.segmented_control(
                            "Population",
                            ("All members", "Top performers"),
                            default=default_population_scope,
                            required=True,
                            key=population_scope_key,
                            label_visibility="collapsed",
                            width="stretch",
                        )
                    with top_column:
                        default_top_x = min(12, result.config.population_size)
                        top_x = st.slider(
                            "Top X performers",
                            min_value=1,
                            max_value=result.config.population_size,
                            value=default_top_x,
                            key=top_x_key,
                            label_visibility="collapsed",
                            help=(
                                "Choose how many of the top performers to show. "
                                f"Double-click to reset to {default_top_x}."
                            ),
                            disabled=population_scope == "All members",
                        )
                        visible_count = (
                            result.config.population_size
                            if population_scope == "All members"
                            else int(top_x)
                        )

                st.button(
                    "Reset top performers",
                    key=reset_top_x_key,
                    on_click=reset_slider_value,
                    args=(top_x_key, default_top_x),
                )

                install_control_shortcuts(top_x_key, reset_top_x_key)

            st.markdown(
                measurement_strip(snapshot, result, visible_count, compact=True),
                unsafe_allow_html=True,
            )
        with chart:
            st.markdown(
                compact_fitness_chart(
                    result,
                    generation,
                    maximum_fitness=maximum_fitness,
                    minimum_fitness=minimum_fitness,
                    workspace=True,
                    reference_fitness=(
                        problem.reference_peak_fitness
                        if result_key == "3D landscape"
                        else None
                    ),
                ),
                unsafe_allow_html=True,
            )

    visible_population = ranked_population(snapshot, visible_count)
    top_population = ranked_population(
        snapshot,
        int(st.session_state.get(top_x_key, min(12, result.config.population_size))),
    )
    landscape_data: dict[str, Any] | None = None
    if result_key == "Phrase":
        render_phrase_population(
            problem,
            visible_population,
            expanded=population_scope == "All members",
        )
    else:
        landscape_data = render_landscape(
            result,
            problem,
            generation,
            prefix,
            visible_population,
            top_population,
        )

    if landscape_data is not None:
        render_landscape_frame_data(prefix, landscape_data)
        sync_landscape_frame(prefix, generation)

    if st.session_state[playing_key]:
        st.button(
            "Advance animation frame",
            key=f"{prefix}_auto_advance",
            on_click=advance_playback,
            args=(generation_key, playing_key, result.generations),
        )
        delay = NORMAL_PLAYBACK_DELAY_SECONDS / float(st.session_state[speed_key])
        schedule_animation_frame(
            delay,
            generation,
        )


def save_experiment(
    result_key: str,
    problem: PhraseProblem | LandscapeProblem,
    config: EvolutionConfig,
    *,
    autoplay: bool,
) -> None:
    with st.spinner("Evolving the population…"):
        result = GeneticAlgorithm(problem, config).run()
    run_serial = int(st.session_state.get("run_serial", 0)) + 1
    prefix = f"playback_{run_serial}"
    st.session_state["run_serial"] = run_serial
    st.session_state["experiment"] = (result_key, problem, result, run_serial)
    st.session_state["configuration_open"] = False
    st.session_state[f"{prefix}_generation"] = 0
    st.session_state[f"{prefix}_playing"] = autoplay


def run_default_experiment(demo: str = "Phrase") -> None:
    if demo == "3D landscape":
        seed = landscape_seed_for_page()
        problem: PhraseProblem | LandscapeProblem = make_landscape_problem(seed=seed)
        result_key = "3D landscape"
        target_fitness = landscape_goal_fitness(problem)
        improvement_tolerance = LANDSCAPE_IMPROVEMENT_TOLERANCE
    else:
        problem = PhraseProblem()
        result_key = "Phrase"
        target_fitness = problem.maximum_fitness
        improvement_tolerance = 0.0

    config = EvolutionConfig(
        population_size=(
            LANDSCAPE_DEFAULT_POPULATION_SIZE
            if demo == "3D landscape"
            else 120
        ),
        survive_percent=(
            LANDSCAPE_DEFAULT_SURVIVE_PERCENT
            if demo == "3D landscape"
            else PHRASE_DEFAULT_SURVIVE_PERCENT
        ),
        crossover_percent=(
            LANDSCAPE_DEFAULT_CROSSOVER_PERCENT
            if demo == "3D landscape"
            else PHRASE_DEFAULT_CROSSOVER_PERCENT
        ),
        mutation_percent=(
            LANDSCAPE_DEFAULT_MUTATION_PERCENT
            if demo == "3D landscape"
            else PHRASE_DEFAULT_MUTATION_PERCENT
        ),
        random_percent=(
            LANDSCAPE_DEFAULT_RANDOM_PERCENT
            if demo == "3D landscape"
            else PHRASE_DEFAULT_RANDOM_PERCENT
        ),
        max_generations=200,
        stagnation_limit=80,
        target_fitness=target_fitness,
        seed=seed if demo == "3D landscape" else 112,
        improvement_tolerance=improvement_tolerance,
    )
    save_experiment(result_key, problem, config, autoplay=True)


def configure_run(demo: str) -> None:
    st.caption(
        "CONTROL SHEET / Basic settings are on the first row; the generation mix is on the second."
    )
    basic_columns = st.columns((2, 1, 1, 1, 1), gap="medium")
    with basic_columns[0]:
        if demo == "Phrase":
            target = st.text_input(
                "Target phrase",
                "Genetic Algorithm",
                max_chars=40,
                key="configured_target",
                persist_state="page",
            )
            mutation_scale = 0.55
        else:
            target = ""
            mutation_scale = st.number_input(
                "Mutation step",
                min_value=0.1,
                max_value=1.5,
                value=0.55,
                step=0.05,
                key="configured_mutation_scale",
                persist_state="page",
            )
    with basic_columns[1]:
        population_size = st.number_input(
            "Population",
            min_value=20,
            max_value=500,
            value=(
                LANDSCAPE_DEFAULT_POPULATION_SIZE
                if demo == "3D landscape"
                else 120
            ),
            step=10,
            key="configured_population_size",
            persist_state="page",
        )
    with basic_columns[2]:
        max_generations = st.number_input(
            "Maximum generations",
            min_value=10,
            max_value=500,
            value=200,
            step=10,
            key="configured_max_generations",
            persist_state="page",
        )
    with basic_columns[3]:
        stagnation_limit = st.number_input(
            "No-improvement limit",
            min_value=5,
            max_value=200,
            value=80,
            step=5,
            key="configured_stagnation_limit",
            persist_state="page",
        )
    with basic_columns[4]:
        seed_key = (
            "configured_landscape_seed"
            if demo == "3D landscape"
            else "configured_phrase_seed"
        )
        seed = st.number_input(
            "Random seed",
            min_value=0,
            value=(
                landscape_seed_for_page() if demo == "3D landscape" else 112
            ),
            step=1,
            key=seed_key,
            persist_state="page",
            help=(
                "Rebuilds the terrain and reproduces the same evolutionary run."
                if demo == "3D landscape"
                else "Reproduces the same evolutionary run."
            ),
        )

    st.markdown(
        '<div class="section-label">Next generation mix / percentages · '
        'Shift + scroll to adjust · double-click to reset</div>',
        unsafe_allow_html=True,
    )
    mix_defaults = {
        "configured_survive": (
            LANDSCAPE_DEFAULT_SURVIVE_PERCENT
            if demo == "3D landscape"
            else PHRASE_DEFAULT_SURVIVE_PERCENT
        ),
        "configured_crossover": (
            LANDSCAPE_DEFAULT_CROSSOVER_PERCENT
            if demo == "3D landscape"
            else PHRASE_DEFAULT_CROSSOVER_PERCENT
        ),
        "configured_mutation": (
            LANDSCAPE_DEFAULT_MUTATION_PERCENT
            if demo == "3D landscape"
            else PHRASE_DEFAULT_MUTATION_PERCENT
        ),
        "configured_random_new": (
            LANDSCAPE_DEFAULT_RANDOM_PERCENT
            if demo == "3D landscape"
            else PHRASE_DEFAULT_RANDOM_PERCENT
        ),
    }
    for slider_key, default_value in mix_defaults.items():
        st.session_state.setdefault(slider_key, default_value)

    mix_columns = st.columns(4, gap="medium")
    with mix_columns[0]:
        survive = st.slider(
            "Survive percentage",
            5,
            90,
            step=5,
            format="%d%%",
            key="configured_survive",
            persist_state="page",
            help=(
                "This is the percentage of the population that remains "
                "unchanged and survives to reach the next generation based on "
                "fitness scores. More survival preserves strong solutions but "
                "leaves less room for variety. Hold Shift and scroll to adjust "
                "by 5%. Double-click to reset to "
                f"{mix_defaults['configured_survive']}%."
            ),
        )
    with mix_columns[1]:
        crossover = st.slider(
            "Crossover percentage",
            0,
            90,
            step=5,
            format="%d%%",
            key="configured_crossover",
            persist_state="page",
            help=(
                "This is the percentage of the population that is created by "
                "combining genes from two surviving parents. More crossover "
                "explores new combinations of traits that already performed "
                "well, but leaves less room for mutation and newcomers. Hold "
                "Shift and scroll to adjust by 5%. Double-click to reset to "
                f"{mix_defaults['configured_crossover']}%."
            ),
        )
    with mix_columns[2]:
        mutation = st.slider(
            "Mutation percentage",
            0,
            90,
            step=5,
            format="%d%%",
            key="configured_mutation",
            persist_state="page",
            help=(
                "This is the percentage of the population that is created by "
                "making a small random change to a surviving member. More "
                "mutation can help escape local peaks, but may also disrupt "
                "strong solutions. Hold Shift and scroll to adjust by 5%. "
                "Double-click to reset to "
                f"{mix_defaults['configured_mutation']}%."
            ),
        )
    with mix_columns[3]:
        random_new = st.slider(
            "Random newcomers percentage",
            0,
            90,
            step=5,
            format="%d%%",
            key="configured_random_new",
            persist_state="page",
            help=(
                "This is the percentage of the population that consists of "
                "entirely new random members. More newcomers explore distant "
                "parts of the search space, but usually lower the population's "
                "average fitness. Hold Shift and scroll to adjust by 5%. "
                "Double-click to reset to "
                f"{mix_defaults['configured_random_new']}%."
            ),
        )

    for slider_key, label, minimum, maximum in GENERATION_MIX_SLIDERS:
        st.button(
            f"Decrease {label} percentage",
            key=f"{slider_key}_wheel_decrement",
            on_click=adjust_percentage_slider,
            args=(slider_key, -GENERATION_MIX_STEP, minimum, maximum),
        )
        st.button(
            f"Increase {label} percentage",
            key=f"{slider_key}_wheel_increment",
            on_click=adjust_percentage_slider,
            args=(slider_key, GENERATION_MIX_STEP, minimum, maximum),
        )
        st.button(
            f"Reset {label} percentage",
            key=f"{slider_key}_double_click_reset",
            on_click=reset_slider_value,
            args=(slider_key, mix_defaults[slider_key]),
        )
    install_mix_slider_controls()

    percentage_total = survive + crossover + mutation + random_new
    submit_column, status_column, autoplay_column = st.columns(
        (1.4, 2.4, 1.2), vertical_alignment="center"
    )
    with autoplay_column:
        autoplay = st.toggle(
            "Play automatically",
            value=True,
            key="configured_autoplay",
            persist_state="page",
            help="Begin the visual story at generation zero after the run completes.",
        )
    with submit_column:
        submitted = st.button(
            "Run Genetic Algorithm",
            type="primary",
            width="stretch",
            disabled=percentage_total != 100,
            key="configured_run",
        )
    with status_column:
        if percentage_total == 100:
            st.caption("MIX TOTAL / 100% · ready to evolve")
        else:
            st.error(f"Mix total is {percentage_total}%; it must be 100%.")

    if not submitted:
        return

    try:
        if demo == "Phrase":
            problem = PhraseProblem(target=target)
            target_fitness = problem.maximum_fitness
            improvement_tolerance = 0.0
            result_key = "Phrase"
        else:
            problem = make_landscape_problem(
                mutation_scale=float(mutation_scale),
                seed=int(seed),
            )
            target_fitness = landscape_goal_fitness(problem)
            improvement_tolerance = LANDSCAPE_IMPROVEMENT_TOLERANCE
            result_key = "3D landscape"

        config = EvolutionConfig(
            population_size=int(population_size),
            survive_percent=survive,
            crossover_percent=crossover,
            mutation_percent=mutation,
            random_percent=random_new,
            max_generations=int(max_generations),
            stagnation_limit=int(stagnation_limit),
            target_fitness=target_fitness,
            seed=int(seed),
            improvement_tolerance=improvement_tolerance,
        )
        save_experiment(
            result_key,
            problem,
            config,
            autoplay=autoplay,
        )
        st.rerun()
    except ValueError as error:
        st.error(str(error))


selected_demo = st.session_state.get("demo_mode", "Phrase")
hero_title = (
    'Watch a Population Evolve to Reach the <span class="title-accent">Peak</span>'
    if selected_demo == "3D landscape"
    else 'Watch a Population Evolve to Spell <span class="title-accent">Genetic Algorithm</span>'
)

st.markdown(
    f"""
    <div class="hero-panel">
        <div class="hero-meta">
            <span>Genetic Algorithm Blueprint / Lab Sheet 001</span>
        </div>
        <h1 class="hero-title">{hero_title}</h1>
    </div>
    """,
    unsafe_allow_html=True,
)

mode_column, settings_column, help_column = st.columns(
    (4.8, 1.2, 1.2), gap="medium", vertical_alignment="bottom"
)
with mode_column:
    st.markdown(
        '<div class="section-label">Mode selector</div>', unsafe_allow_html=True
    )
    demo = st.radio(
        "Problem",
        ("Phrase", "3D landscape"),
        horizontal=True,
        label_visibility="collapsed",
        key="demo_mode",
        on_change=reset_population_controls,
    )

with settings_column:
    configuration_open = st.session_state.get("configuration_open", False)
    st.button(
        "Configure run",
        type="primary",
        icon=(
            ":material/keyboard_arrow_up:"
            if configuration_open
            else ":material/keyboard_arrow_down:"
        ),
        icon_position="right",
        width="stretch",
        key="configure_button",
        on_click=toggle_configuration,
    )

with help_column:
    st.button(
        "How this works →",
        width="stretch",
        on_click=set_app_view,
        args=("guide",),
    )

active_experiment = st.session_state.get("experiment")
if active_experiment is not None:
    reselect_landscape = st.button(
        "Start a new 3D landscape",
        key="reselect_landscape",
    )
    install_landscape_reselection_control("reselect_landscape")
    if reselect_landscape:
        randomize_landscape_seed()
        run_default_experiment("3D landscape")
        st.rerun()

if active_experiment is not None and active_experiment[0] != demo:
    if demo == "3D landscape":
        randomize_landscape_seed()
    run_default_experiment(demo)
    st.rerun()

if st.session_state.get("configuration_open", False):
    with st.container(border=True, key="configuration_panel"):
        st.markdown(
            '<div class="sidebar-index">Configure run / control sheet</div>',
            unsafe_allow_html=True,
        )
        configure_run(demo)
experiment = st.session_state.get("experiment")
if experiment is None:
    with st.container(key="start_experiment_panel"):
        quick_left, quick_center, quick_right = st.columns((1, 1.6, 1))
        with quick_center:
            if st.button(
                "Run Genetic Algorithm",
                type="primary",
                width="stretch",
                key="quick_start",
            ):
                run_default_experiment(demo)
                st.rerun()
else:
    result_key, problem, result, run_serial = experiment
    render_experiment(result_key, problem, result, run_serial)
