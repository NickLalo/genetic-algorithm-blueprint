"""Plain-language guide rendered inside the main Streamlit application."""

from collections.abc import Callable

import streamlit as st


def render_how_this_works(on_back: Callable[[], None]) -> None:
    """Render the guide as an in-app page with reliable state navigation."""

    st.markdown(
        """
        <style>
        .guide-hero, .guide-card, .guide-note {
            background: var(--paper);
            border: 3px solid var(--ink);
            border-radius: 3px;
        }

        .guide-hero {
            box-shadow: 6px 6px 0 var(--blue);
            margin: .5rem 6px 1rem 0;
            padding: clamp(1.15rem, 2.5vw, 2rem);
        }

        .guide-kicker, .card-number, .guide-label {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: .7rem;
            font-weight: 850;
            letter-spacing: .12em;
            text-transform: uppercase;
        }

        .guide-hero h1 {
            font-family: "Arial Black", "Helvetica Neue", Arial, sans-serif;
            font-size: clamp(2.2rem, 5vw, 4.5rem);
            letter-spacing: -.06em;
            line-height: .95;
            margin: .6rem 0;
            text-transform: uppercase;
        }

        .guide-hero p, .guide-card p, .guide-note p {
            line-height: 1.5;
            margin: 0;
        }

        .guide-hero p { max-width: 880px; }

        .guide-section-label {
            border-left-width: 7px;
            font-size: clamp(.92rem, 1.35vw, 1.05rem);
            line-height: 1.25;
            margin: 1.3rem 0 .65rem;
            padding: .18rem 0 .18rem .75rem;
        }

        .guide-card {
            box-shadow: 4px 4px 0 var(--warm-gray);
            min-height: 190px;
            padding: .9rem;
        }

        .guide-card h3 {
            font-family: "Arial Black", "Helvetica Neue", Arial, sans-serif;
            font-size: 1rem;
            margin: .55rem 0;
            text-transform: uppercase;
        }

        .card-number {
            background: var(--yellow);
            border: 2px solid var(--ink);
            display: inline-block;
            padding: .2rem .35rem;
        }

        .guide-note {
            box-shadow: 4px 4px 0 var(--mint);
            margin: .25rem 4px .5rem 0;
            min-height: 105px;
            padding: .85rem 1rem;
        }

        .origin-demo {
            background: var(--paper);
            border: 2px solid var(--ink);
            border-left: 8px solid var(--demo-color);
            box-shadow: 3px 3px 0 var(--warm-gray);
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            margin: .25rem 3px .45rem 0;
            min-height: 92px;
            padding: .65rem;
        }

        .origin-demo strong {
            background: var(--demo-color);
            border: 2px solid var(--ink);
            display: inline-block;
            font-size: .68rem;
            margin-bottom: .45rem;
            padding: .14rem .3rem;
            text-transform: uppercase;
        }

        .demo-sequence { letter-spacing: .04em; }
        .demo-change { background: var(--demo-color); font-weight: 900; }
        .demo-initial { background: var(--demo-color); }
        .demo-new { background: var(--demo-color); border: 1px dashed var(--ink); }

        @media (max-width: 760px) {
            .guide-card, .guide-note { min-height: auto; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    back_column, _ = st.columns((1.2, 5), vertical_alignment="center")
    with back_column:
        st.button(
            "← Back to workbench",
            width="stretch",
            on_click=on_back,
        )

    st.markdown(
        """
        <div class="guide-hero">
            <div class="guide-kicker">Plain-language field guide / GA-001</div>
            <h1>How this works</h1>
            <p>
                A genetic algorithm tries many possible answers at once. It keeps useful
                parts, makes variations, and repeats. Think of it as a fast, controlled
                version of evolution rather than a program that guesses once.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-label guide-section-label">'
        "One generation, from start to finish</div>",
        unsafe_allow_html=True,
    )
    steps = (
        (
            "01",
            "Create",
            "Begin with many random possible answers. Each answer is one population member.",
        ),
        (
            "02",
            "Score",
            "Give every member a fitness score. Higher means it solves more of the problem.",
        ),
        (
            "03",
            "Select",
            "Sort the population and carry its strongest survivors into the next generation.",
        ),
        (
            "04",
            "Mix",
            "Cross survivors, mutate copies, and add random newcomers to make new answers.",
        ),
        (
            "05",
            "Repeat",
            "Score the new population and continue until a stopping rule is reached.",
        ),
    )
    for column, (number, title, description) in zip(st.columns(5, gap="medium"), steps):
        with column:
            st.markdown(
                f"""
                <div class="guide-card">
                    <span class="card-number">{number}</span>
                    <h3>{title}</h3>
                    <p>{description}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        '<div class="section-label guide-section-label">'
        "What the four percentages mean</div>",
        unsafe_allow_html=True,
    )
    mix_items = (
        (
            "Survive",
            "Copies the best members unchanged, protecting progress already made.",
            "#a7d7c5",
        ),
        (
            "Crossover",
            "Combines pieces from two survivors to create a new answer.",
            "#9db7d5",
        ),
        (
            "Mutation",
            "Makes a small random change to explore answers near a survivor.",
            "#d98778",
        ),
        (
            "New",
            "Adds a random member that may escape a local peak where progress stalled.",
            "#e5ca74",
        ),
    )
    for column, (title, description, color) in zip(
        st.columns(4, gap="medium"), mix_items
    ):
        with column:
            st.markdown(
                f"""
                <div class="guide-note" style="box-shadow: 4px 4px 0 {color};">
                    <div class="guide-label">{title}</div>
                    <p>{description}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        '<div class="section-label guide-section-label">'
        "How those operations appear in playback</div>",
        unsafe_allow_html=True,
    )
    examples = (
        (
            "I · Initial",
            "#d6cdbd",
            "<span class='demo-sequence demo-initial'>rQvKti pWmLzNso</span>",
        ),
        (
            "S · Survivor",
            "#a7d7c5",
            "<span class='demo-sequence'>Genetic Algorithm</span>",
        ),
        (
            "X · Crossover",
            "#9db7d5",
            "<span class='demo-sequence'>Gene<span class='demo-change'>tic Algo</span>rithm</span>",
        ),
        (
            "M · Mutation",
            "#d98778",
            "<span class='demo-sequence'>Genetic Algori<span class='demo-change'>x</span>hm</span>",
        ),
        (
            "N · New",
            "#e5ca74",
            "<span class='demo-sequence demo-new'>qWmRt pLzNvaXso</span>",
        ),
    )
    for column, (label, color, sequence) in zip(st.columns(5, gap="medium"), examples):
        with column:
            st.markdown(
                f"""
                <div class="origin-demo" style="--demo-color:{color};">
                    <strong>{label}</strong><br>{sequence}
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.caption(
        "COLOR + LETTER LABEL / reproduction method · UNDERLINE / character matches the target"
    )

    phrase_column, landscape_column, controls_column = st.columns(3, gap="medium")
    details = (
        (
            phrase_column,
            "Phrase mode",
            "Each member is text. It earns one point for every character that matches the target in the same position.",
        ),
        (
            landscape_column,
            "3D landscape",
            "Each member is an (x, y) point. Its fitness is the surface height, and the demo accepts any point within 0.5% of the highest reference peak.",
        ),
        (
            controls_column,
            "Reading playback",
            "Playback reuses saved generations. Filters change which members are visible, not the algorithm or its history.",
        ),
    )
    for column, title, description in details:
        with column:
            st.markdown(
                f"""
                <div class="guide-note">
                    <div class="guide-label">{title}</div>
                    <p>{description}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
