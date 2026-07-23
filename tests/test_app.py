import json
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

import ga_blueprint


def open_configuration(app: AppTest) -> AppTest:
    app = (
        next(button for button in app.button if button.key == "configure_button")
        .click()
        .run()
    )
    next(
        toggle for toggle in app.toggle if toggle.label == "Play automatically"
    ).set_value(False).run()
    return app


def run_evolution(app: AppTest) -> AppTest:
    return (
        next(button for button in app.button if button.key == "configured_run")
        .click()
        .run()
    )


def population_row_count(app: AppTest) -> int:
    register = next(
        block.value
        for block in app.markdown
        if 'class="population-register population-focus"' in block.value
    )
    return register.count('class="population-row ')


def measurement_markup(app: AppTest) -> str:
    return next(
        block.value
        for block in app.markdown
        if 'class="measurement-strip' in block.value
    )


def measurement_attribute(app: AppTest, name: str) -> str:
    markup = measurement_markup(app)
    marker = f'data-{name}="'
    return markup.split(marker, maxsplit=1)[1].split('"', maxsplit=1)[0]


def test_phrase_ui_run_has_no_exceptions() -> None:
    app = AppTest.from_file("app.py", default_timeout=20).run()

    assert (
        next(button for button in app.button if button.key == "configure_button").icon
        == ":material/keyboard_arrow_down:"
    )
    app = open_configuration(app)
    assert (
        next(button for button in app.button if button.key == "configure_button").icon
        == ":material/keyboard_arrow_up:"
    )
    assert app.text_input[0].value == "Genetic Algorithm"
    mix_sliders = [
        slider
        for slider in app.slider
        if slider.label
        in {
            "Survive percentage",
            "Crossover percentage",
            "Mutation percentage",
            "Random newcomers percentage",
        }
    ]
    assert len(mix_sliders) == 4
    assert all(slider.proto.format == "%d%%" for slider in mix_sliders)
    slider_help = {slider.label: slider.proto.help for slider in mix_sliders}
    assert "highest-fitness members unchanged" in slider_help["Survive percentage"]
    assert "combining genes from two surviving parents" in slider_help[
        "Crossover percentage"
    ]
    assert "escape local peaks" in slider_help["Mutation percentage"]
    assert "entirely new random members" in slider_help[
        "Random newcomers percentage"
    ]
    assert all(
        "Hold Shift and scroll to adjust by 5%." in help_text
        for help_text in slider_help.values()
    )
    assert any(
        "Next generation mix / percentages" in block.value
        for block in app.markdown
    )
    assert (
        next(item for item in app.number_input if item.label == "Random seed").value
        == 112
    )
    app = run_evolution(app)

    assert not list(app.exception)
    assert len(app.metric) == 0
    assert len(app.get("plotly_chart")) == 0
    assert measurement_attribute(app, "members") == "12 / 120"
    assert population_row_count(app) == 12
    assert any('class="fitness-panel' in block.value for block in app.markdown)
    fitness_markup = next(
        block.value for block in app.markdown if 'class="fitness-panel' in block.value
    )
    assert "workspace-fitness-panel" in fitness_markup
    assert 'viewBox="0 0 760 280"' in fitness_markup
    assert 'preserveAspectRatio="xMidYMid meet"' in fitness_markup
    assert "compact-measurements" in measurement_markup(app)
    assert 'class="chart-axis x-axis-label"' in fitness_markup
    assert 'class="chart-axis y-axis-label"' in fitness_markup
    assert all("Matching genes" not in block.value for block in app.markdown)
    assert next(
        group for group in app.get("button_group") if group.label == "Population"
    )
    assert all(button.label != "Expand analysis ↗" for button in app.button)
    assert any(
        "<kbd>Return / ⇧ Q</kbd> Start" in block.value
        and "<kbd>Q / E</kbd> − / + Step" in block.value
        and "<kbd>⇧ E</kbd> End" in block.value
        for block in app.markdown
    )
    shortcut_script = next(
        element.proto.body
        for element in app.get("html")
        if "__gaKeyboardHandler" in element.proto.body
    )
    assert 'event.shiftKey && key === "q"' in shortcut_script
    assert 'event.shiftKey && key === "e"' in shortcut_script
    assert 'paused && key === "q"' in shortcut_script
    assert 'paused && key === "e"' in shortcut_script
    assert "ArrowLeft" not in shortcut_script
    fitness_position = next(
        index
        for index, block in enumerate(app.markdown)
        if 'class="fitness-panel' in block.value
    )
    population_position = next(
        index
        for index, block in enumerate(app.markdown)
        if 'class="population-register population-focus"' in block.value
    )
    assert fitness_position < population_position


def test_quick_start_advances_one_generation_without_stalling() -> None:
    app = AppTest.from_file("app.py", default_timeout=20).run()

    assert any(
        "Watch a Population Evolve to Spell" in block.value
        and 'class="title-accent">Genetic Algorithm</span>' in block.value
        for block in app.markdown
    )
    next(button for button in app.button if button.key == "quick_start").click().run()
    timer_scripts = [
        element.proto.body
        for element in app.get("html")
        if "__gaAnimationTimer" in element.proto.body
    ]
    assert len(timer_scripts) == 1
    timer_script = timer_scripts[0]
    assert "}, 274);" in timer_script
    assert all(selectbox.label != "Frame step" for selectbox in app.selectbox)
    speed = next(
        selectbox for selectbox in app.selectbox if selectbox.label == "Playback speed"
    )
    assert speed.value == 1.0
    assert speed.options == [
        "Speed: 0.25×",
        "Speed: 0.5×",
        "Speed: 0.75×",
        "Speed: 1× · Normal",
        "Speed: 1.25×",
        "Speed: 1.5×",
        "Speed: 1.75×",
        "Speed: 2×",
        "Speed: 2.25×",
        "Speed: 2.5×",
        "Speed: 2.75×",
        "Speed: 3×",
    ]

    next(
        button for button in app.button if button.label == "Advance animation frame"
    ).click().run()
    assert measurement_attribute(app, "generation").startswith("1 /")
    next(
        button for button in app.button if button.label == "Advance animation frame"
    ).click().run()

    assert not list(app.exception)
    assert measurement_attribute(app, "generation").startswith("2 /")
    assert any(button.label == "Ⅱ Pause" for button in app.button)


def test_phrase_ui_can_step_and_filter_to_top_x() -> None:
    app = AppTest.from_file("app.py", default_timeout=20).run()
    app = open_configuration(app)
    app = run_evolution(app)

    next(button for button in app.button if button.label == "+ Step").click().run()
    assert measurement_attribute(app, "generation").startswith("1 /")
    story_markup = next(
        block.value
        for block in app.markdown
        if 'class="composition-strip"' in block.value
    )
    assert story_markup.index("<p>") < story_markup.index('class="sidebar-index"')
    assert "X · Crossover 12" in story_markup
    assert "N · New 12" in story_markup

    next(
        slider for slider in app.slider if slider.label == "Top X performers"
    ).set_value(40).run()

    assert not list(app.exception)
    assert measurement_attribute(app, "members") == "40 / 120"
    assert population_row_count(app) == 40

    next(
        button for button in app.button if button.label == "Reset top performers"
    ).click().run()

    top_x = next(slider for slider in app.slider if slider.label == "Top X performers")
    assert top_x.value == 12
    assert measurement_attribute(app, "members") == "12 / 120"
    assert population_row_count(app) == 12
    shortcut_script = next(
        element.proto.body
        for element in app.get("html")
        if "__gaTopXDoubleClickHandler" in element.proto.body
    )
    assert 'addEventListener("dblclick", resetTopX)' in shortcut_script
    assert (
        ".st-key-playback_1_top_x [data-testid='stSlider']" in shortcut_script
    )
    assert "[data-baseweb='slider']" not in shortcut_script


def test_all_members_expands_population_without_changing_filter_spacing() -> None:
    app = AppTest.from_file("app.py", default_timeout=20).run()
    next(button for button in app.button if button.key == "quick_start").click().run()

    population_control = next(
        group for group in app.get("button_group") if group.label == "Population"
    )
    population_control.set_value("All members").run()

    register = next(
        block.value
        for block in app.markdown
        if 'class="population-register population-focus population-all"' in block.value
    )
    top_x = next(slider for slider in app.slider if slider.label == "Top X performers")
    assert not list(app.exception)
    assert register.count('class="population-row ') == 120
    assert "population-resize" not in register
    assert measurement_attribute(app, "members") == "120 / 120"
    assert top_x.disabled

    next(
        group for group in app.get("button_group") if group.label == "Population"
    ).set_value("Top performers").run()

    assert population_row_count(app) == 12
    assert not next(
        slider for slider in app.slider if slider.label == "Top X performers"
    ).disabled


def test_phrase_ui_playback_reaches_the_end() -> None:
    app = AppTest.from_file("app.py", default_timeout=20).run()
    app = open_configuration(app)
    next(
        number_input
        for number_input in app.number_input
        if number_input.label == "Maximum generations"
    ).set_value(10)
    app = run_evolution(app)

    next(
        selectbox for selectbox in app.selectbox if selectbox.label == "Playback speed"
    ).set_value(3.0)
    next(button for button in app.button if button.label == "▶ Play").click().run()
    for _ in range(10):
        next(
            button for button in app.button if button.label == "Advance animation frame"
        ).click().run()

    assert not list(app.exception)
    assert measurement_attribute(app, "generation") == "10 / 10"
    assert any(button.label == "▶ Play" for button in app.button)


def test_start_rewinds_and_keeps_playback_running() -> None:
    app = AppTest.from_file("app.py", default_timeout=20).run()
    next(button for button in app.button if button.key == "quick_start").click().run()
    next(
        button for button in app.button if button.label == "Advance animation frame"
    ).click().run()

    next(button for button in app.button if button.label == "Start").click().run()

    assert not list(app.exception)
    assert measurement_attribute(app, "generation").startswith("0 /")
    assert any(button.label == "Ⅱ Pause" for button in app.button)
    assert any(button.label == "Advance animation frame" for button in app.button)


def test_phrase_ui_handles_a_run_that_finishes_at_generation_zero() -> None:
    app = AppTest.from_file("app.py", default_timeout=20).run()
    app = open_configuration(app)
    app.text_input[0].set_value("a")
    app = run_evolution(app)

    assert not list(app.exception)
    assert measurement_attribute(app, "generation") == "0 / 0"
    assert next(button for button in app.button if button.label == "▶ Play").disabled


def test_shift_wheel_controls_adjust_mix_sliders_and_respect_bounds() -> None:
    app = AppTest.from_file("app.py", default_timeout=20).run()
    app = open_configuration(app)

    survive = next(
        slider for slider in app.slider if slider.label == "Survive percentage"
    )
    assert survive.value == 40
    app = next(
        button
        for button in app.button
        if button.key == "configured_survive_wheel_increment"
    ).click().run()
    assert next(
        slider for slider in app.slider if slider.label == "Survive percentage"
    ).value == 45

    app = next(
        button
        for button in app.button
        if button.key == "configured_survive_wheel_decrement"
    ).click().run()
    survive = next(
        slider for slider in app.slider if slider.label == "Survive percentage"
    )
    survive.set_value(5).run()
    app = next(
        button
        for button in app.button
        if button.key == "configured_survive_wheel_decrement"
    ).click().run()
    assert next(
        slider for slider in app.slider if slider.label == "Survive percentage"
    ).value == 5

    crossover = next(
        slider for slider in app.slider if slider.label == "Crossover percentage"
    )
    crossover.set_value(90).run()
    app = next(
        button
        for button in app.button
        if button.key == "configured_crossover_wheel_increment"
    ).click().run()
    assert (
        next(
            slider
            for slider in app.slider
            if slider.label == "Crossover percentage"
        ).value
        == 90
    )

    wheel_script = next(
        element.proto.body
        for element in app.get("html")
        if "__gaMixSliderWheelHandler" in element.proto.body
    )
    assert "!event.shiftKey" in wheel_script
    assert "event.deltaY || event.deltaX" in wheel_script
    assert "wheelDelta < 0" in wheel_script
    assert "control.increment" in wheel_script
    assert "control.decrement" in wheel_script
    assert "passive: false" in wheel_script
    assert "[data-testid='stSlider']" in wheel_script
    assert "input[type=\"range\"]" in wheel_script
    for key in (
        "configured_survive",
        "configured_crossover",
        "configured_mutation",
        "configured_random_new",
    ):
        assert f".st-key-{key} [data-testid='stSlider']" in wheel_script
        assert f".st-key-{key}_wheel_decrement button" in wheel_script
        assert f".st-key-{key}_wheel_increment button" in wheel_script

    assert not list(app.exception)


def test_landscape_ui_run_has_no_exceptions() -> None:
    app = AppTest.from_file("app.py", default_timeout=20).run()

    app.radio[0].set_value("3D landscape").run()
    assert any(
        "Watch a Population Evolve to Reach the" in block.value
        and 'class="title-accent">Peak</span>' in block.value
        for block in app.markdown
    )
    app = open_configuration(app)
    page_seed = app.session_state["landscape_page_seed"]
    seed_input = next(
        item for item in app.number_input if item.label == "Random seed"
    )
    assert seed_input.value == page_seed
    configured_numbers = {item.label: item.value for item in app.number_input}
    assert configured_numbers["Mutation step"] == pytest.approx(0.55)
    assert configured_numbers["Population"] == 30
    assert configured_numbers["Maximum generations"] == 200
    assert configured_numbers["No-improvement limit"] == 80
    assert {
        slider.label: slider.value
        for slider in app.slider
        if slider.label
        in {
            "Survive percentage",
            "Crossover percentage",
            "Mutation percentage",
            "Random newcomers percentage",
        }
    } == {
        "Survive percentage": 20,
        "Crossover percentage": 20,
        "Mutation percentage": 30,
        "Random newcomers percentage": 30,
    }
    seed_input.set_value(112).run()
    app = run_evolution(app)

    assert not list(app.exception)
    assert len(app.get("plotly_chart")) == 1
    result = app.session_state["experiment"][2]
    problem = app.session_state["experiment"][1]
    assert result.stop_reason == "target fitness reached"
    assert result.generations < result.config.max_generations
    assert (
        app.session_state["experiment"][1].reference_peak_fitness
        - result.history[-1].best_fitness
        <= app.session_state["experiment"][1].reference_peak_fitness * 0.005
    )
    assert result.config.improvement_tolerance == 1e-6
    assert result.config.seed == 112
    assert problem.seed == result.config.seed
    assert result.config.target_fitness == pytest.approx(
        problem.goal_fitness
    )
    assert f"{result.history[0].best_fitness:.4f}" in measurement_markup(app)
    fitness_markup = next(
        block.value for block in app.markdown if 'class="fitness-panel' in block.value
    )
    assert f"REFERENCE PEAK {problem.reference_peak_fitness:.4f}" in fitness_markup
    assert "GOAL ≥ 99.5% OF PEAK" in fitness_markup
    assert "Accepted peak range: 99.5% or better" in fitness_markup
    assert "exploration included" in fitness_markup

    population_control = next(
        group for group in app.get("button_group") if group.label == "Population"
    )
    assert population_control.value == "All members"
    assert measurement_attribute(app, "members") == "30 / 30"
    assert next(
        slider for slider in app.slider if slider.label == "Top X performers"
    ).disabled

    population_control.set_value("Top performers").run()
    next(
        slider for slider in app.slider if slider.label == "Top X performers"
    ).set_value(9).run()

    assert not list(app.exception)
    assert measurement_attribute(app, "members") == "9 / 30"


def test_landscape_seed_control_changes_the_rendered_space() -> None:
    runs = []
    for seed in (101, 202):
        app = AppTest.from_file("app.py", default_timeout=20).run()
        app.radio[0].set_value("3D landscape").run()
        app = open_configuration(app)
        seed_input = next(
            item for item in app.number_input if item.label == "Random seed"
        )
        seed_input.set_value(seed).run()
        app = run_evolution(app)
        runs.append(
            (
                app.session_state["experiment"][1],
                json.loads(app.get("plotly_chart")[0].proto.spec)["data"][0]["z"],
            )
        )
        assert not list(app.exception)

    (first_problem, first_surface), (second_problem, second_surface) = runs
    assert first_problem.seed == 101
    assert second_problem.seed == 202
    assert first_problem.reference_peak != second_problem.reference_peak
    assert first_surface != second_surface


def test_landscape_seed_is_random_per_page_and_stable_across_reruns() -> None:
    with patch("secrets.randbelow", side_effect=(314159, 271828)):
        first_page = AppTest.from_file("app.py", default_timeout=20).run()
        first_page.radio[0].set_value("3D landscape").run()
        first_page = open_configuration(first_page)
        first_seed = first_page.session_state["landscape_page_seed"]

        next(
            item for item in first_page.number_input if item.label == "Population"
        ).set_value(130).run()

        second_page = AppTest.from_file("app.py", default_timeout=20).run()
        second_page.radio[0].set_value("3D landscape").run()
        second_page = open_configuration(second_page)
        second_seed = second_page.session_state["landscape_page_seed"]

    assert first_seed == 314159
    assert first_page.session_state["landscape_page_seed"] == first_seed
    assert second_seed == 271828


def test_reselecting_landscape_randomizes_seed_and_starts_a_new_run() -> None:
    with patch("secrets.randbelow", side_effect=(314159, 271828)):
        app = AppTest.from_file("app.py", default_timeout=20).run()
        next(button for button in app.button if button.key == "quick_start").click().run()

        app.radio[0].set_value("3D landscape").run()
        first_serial = app.session_state["run_serial"]
        first_problem = app.session_state["experiment"][1]
        assert first_problem.seed == 314159

        app = open_configuration(app)
        assert next(
            item for item in app.number_input if item.label == "Random seed"
        ).value == 314159
        next(
            button for button in app.button if button.key == "reselect_landscape"
        ).click().run()

    second_problem = app.session_state["experiment"][1]
    second_result = app.session_state["experiment"][2]
    assert app.session_state["run_serial"] == first_serial + 1
    assert app.session_state["landscape_page_seed"] == 271828
    assert app.session_state["configured_landscape_seed"] == 271828
    assert second_problem.seed == 271828
    assert second_result.config.seed == 271828
    assert second_problem.reference_peak != first_problem.reference_peak
    reselection_script = next(
        element.proto.body
        for element in app.get("html")
        if "__gaLandscapeReselectClickHandler" in element.proto.body
    )
    assert '[role="radiogroup"] label' in reselection_script
    assert 'input[type="radio"]' in reselection_script
    assert "input && input.checked" in reselection_script
    assert ".st-key-reselect_landscape button" in reselection_script
    assert 'doc.addEventListener("pointerdown", onPointerDown, true)' in reselection_script
    assert 'doc.addEventListener("click", onClick, true)' in reselection_script
    assert not list(app.exception)


def test_landscape_run_supports_a_hot_reloaded_legacy_problem_class() -> None:
    current_problem_class = ga_blueprint.LandscapeProblem

    class LegacyLandscapeProblem:
        """Proxy the previous class shape, which had no relative-goal properties."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            if "seed" in kwargs:
                raise TypeError("unexpected keyword argument 'seed'")
            self._problem = current_problem_class(*args, **kwargs)

        def __getattr__(self, name: str) -> object:
            if name in {"goal_fitness", "goal_tolerance_percent", "seed"}:
                raise AttributeError(name)
            return getattr(self._problem, name)

    with patch.object(ga_blueprint, "LandscapeProblem", LegacyLandscapeProblem):
        app = AppTest.from_file("app.py", default_timeout=20).run()
        app.radio[0].set_value("3D landscape").run()
        next(button for button in app.button if button.key == "quick_start").click().run()

    assert not list(app.exception)
    problem = app.session_state["experiment"][1]
    result = app.session_state["experiment"][2]
    assert result.config.target_fitness == pytest.approx(
        problem.reference_peak_fitness * 0.995
    )


def test_switching_from_phrase_starts_a_stable_landscape_run() -> None:
    app = AppTest.from_file("app.py", default_timeout=20).run()
    next(button for button in app.button if button.key == "quick_start").click().run()
    phrase_run_serial = app.session_state["run_serial"]

    app.radio[0].set_value("3D landscape").run()

    assert not list(app.exception)
    assert app.session_state["experiment"][0] == "3D landscape"
    assert app.session_state["run_serial"] == phrase_run_serial + 1
    result = app.session_state["experiment"][2]
    problem = app.session_state["experiment"][1]
    assert result.config.population_size == 30
    assert result.config.percentages == (20, 20, 30, 30)
    assert result.config.max_generations == 200
    assert result.config.stagnation_limit == 80
    assert problem.seed == result.config.seed
    assert measurement_attribute(app, "members") == "30 / 30"
    assert measurement_attribute(app, "generation").startswith("0 /")
    assert any(button.label == "Ⅱ Pause" for button in app.button)
    field_plot = app.get("plotly_chart")[0]
    field_plot_id = field_plot.proto.id
    field_spec = json.loads(field_plot.proto.spec)
    field_config = json.loads(field_plot.proto.config)
    assert len(field_spec["data"]) == 14
    assert field_spec["layout"]["height"] == 470
    assert field_spec["layout"]["uirevision"] == "playback_2"
    assert field_config["scrollZoom"] is False
    assert field_spec["data"][0]["scene"] == "scene"
    assert field_spec["data"][7]["scene"] == "scene2"
    assert field_spec["data"][0]["coloraxis"] == "coloraxis"
    assert field_spec["data"][7]["coloraxis"] == "coloraxis"
    assert field_spec["data"][1]["marker"]["symbol"] == "square"
    assert field_spec["data"][1]["marker"]["color"] == "#e5ca74"
    assert field_spec["data"][6]["marker"]["symbol"] == "square"
    assert field_spec["data"][8]["marker"]["symbol"] == "square"
    assert field_spec["data"][8]["marker"]["color"] == "#e5ca74"
    assert field_spec["data"][13]["marker"]["symbol"] == "square"
    assert field_spec["data"][5]["marker"]["symbol"] == "square"
    assert field_spec["data"][5]["marker"]["color"] == "#e5ca74"
    assert field_spec["data"][12]["marker"]["symbol"] == "square"
    assert field_spec["data"][12]["marker"]["color"] == "#e5ca74"
    assert "colorbar" in field_spec["layout"]["coloraxis"]
    assert field_spec["layout"]["coloraxis"]["colorbar"]["y"] == 0.52
    assert "colorbar" not in field_spec["data"][0]
    assert "colorbar" not in field_spec["data"][7]
    assert field_spec["layout"]["scene"]["domain"]["y"] == [0.03, 0.96]
    assert field_spec["layout"]["scene2"]["domain"]["y"] == [0.03, 0.96]
    assert field_spec["layout"]["scene"]["camera"]["center"]["z"] == -0.22
    assert field_spec["layout"]["scene2"]["camera"]["center"]["z"] == -0.22
    global_eye = field_spec["layout"]["scene"]["camera"]["eye"]
    assert field_spec["layout"]["scene2"]["camera"]["eye"] == global_eye
    ridge_delta_x = problem._ridge_nodes[-1][0] - problem._ridge_nodes[0][0]
    ridge_delta_y = problem._ridge_nodes[-1][1] - problem._ridge_nodes[0][1]
    assert abs(ridge_delta_x * global_eye["x"] + ridge_delta_y * global_eye["y"]) < 1e-9
    assert field_spec["layout"]["scene"]["xaxis"]["range"] == [-6.0, 6.0]
    detail_x_range = field_spec["layout"]["scene2"]["xaxis"]["range"]
    assert abs((detail_x_range[1] - detail_x_range[0]) - 2.64) < 1e-9
    assert [item["text"] for item in field_spec["layout"]["annotations"]] == [
        "GLOBAL LANDSCAPE",
        "TOP PERFORMERS · 4.5× ZOOM",
    ]
    assert any(
        "Fitness field legend" in block.value and "Best path" in block.value
        for block in app.markdown
    )
    assert any(
        "CTRL + SCROLL / zoom · DRAG / rotate · WASD + ARROWS / pan"
        in block.value
        for block in app.markdown
    )
    camera_script = next(
        element.proto.body
        for element in app.get("html")
        if "__gaLandscapeCameraController" in element.proto.body
    )
    assert 'activeScene = "scene"' in camera_script
    assert ': "scene2"' in camera_script
    assert 'key === "w" || event.key === "ArrowUp"' in camera_script
    assert 'key === "a" || event.key === "ArrowLeft"' in camera_script
    assert "Math.hypot" in camera_script
    assert 'chart.on("plotly_relayout", onRelayout)' in camera_script
    assert "center: shifted(" in camera_script
    assert "eye: shifted(" in camera_script
    assert "if (!event.ctrlKey) return;" in camera_script
    assert 'chart.addEventListener("wheel", onWheel, wheelOptions)' in camera_script
    assert "passive: false" in camera_script
    assert "window.Plotly.relayout" in camera_script
    assert 'document.addEventListener("keydown", onKeyDown, true)' in camera_script

    next(
        button for button in app.button if button.label == "Advance animation frame"
    ).click().run()

    assert not list(app.exception)
    assert measurement_attribute(app, "generation").startswith("1 /")
    updated_field_plot = app.get("plotly_chart")[0]
    assert updated_field_plot.proto.id == field_plot_id
    assert len(json.loads(updated_field_plot.proto.spec)["data"]) == 14
    sync_script = next(
        element.proto.body
        for element in app.get("html")
        if "landscape_frame_data" in element.proto.body
    )
    assert "[1,2,3,4,5,6,8,9,10,11,12,13]" in sync_script


def test_how_this_works_page_and_back_button_render() -> None:
    app = AppTest.from_file("app.py", default_timeout=20).run()

    next(
        button for button in app.button if button.label == "How this works →"
    ).click().run()

    assert not list(app.exception)
    assert any("How this works" in block.value for block in app.markdown)
    assert [button.label for button in app.button] == ["← Back to workbench"]

    app.button[0].click().run()

    assert not list(app.exception)
    assert any(button.key == "configure_button" for button in app.button)
