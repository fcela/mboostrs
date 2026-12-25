"""The agent guide's topic sections ship, run, and install (claims-discovery benchmark)."""

import importlib.util
import re
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

import mboostrs
from mboostrs.agent_docs import TOPICS

REPO = Path(__file__).resolve().parents[1]
DOC_TOPICS = REPO / "docs" / "skills" / "analyzing-data-with-mboostrs" / "topics"


@pytest.mark.parametrize("topic", list(TOPICS))
def test_shipped_topic_matches_the_docs_copy(topic):
    shipped = Path(mboostrs.agent.agent_guide(topic, path_only=True)).read_bytes()
    assert shipped == (DOC_TOPICS / TOPICS[topic][0]).read_bytes(), (
        f"python/mboostrs/agent_docs/topics/{TOPICS[topic][0]} drifted from "
        "docs/skills/.../topics/; copy the docs file over it")


def test_every_docs_topic_is_registered():
    on_disk = {p.name for p in DOC_TOPICS.glob("*.md")}
    assert on_disk == {filename for filename, _ in TOPICS.values()}


def test_index_lists_every_topic_and_the_skill_names_them():
    index = mboostrs.agent.agent_guide("index")
    skill = mboostrs.agent.agent_guide()
    for topic in TOPICS:
        assert topic in index
        assert f'"{topic}"' in skill, f"SKILL.md does not point at topic {topic!r}"


def test_unknown_topic_names_the_topics():
    with pytest.raises(ValueError, match="missing-data"):
        mboostrs.agent.agent_guide("missing")


# Topics that state the method in prose and have no runnable block. A topic
# with a python block must not be listed here, and a topic listed here must not
# gain one without being removed from this set.
PROSE_TOPICS = {
    "insights", "before-the-first-fit", "screen-and-draft", "fit-and-tune",
    "interactions-and-terms", "distributional-branch",
    "sensitivity-and-contrasts", "explain", "pitfalls", "interpretation",
    "reading-a-fit", "closing-the-analysis", "discover-limits", "task-map",
    "answering-a-question", "writing-the-report",
}

#: Largest guide file an agent tool shows in one read is about 9,000 characters;
#: the entry point is held to a tighter limit so it fits with its index.
GUIDE_LIMIT = 9000
ENTRY_LIMIT = 8000


def test_prose_topics_are_registered():
    assert PROSE_TOPICS <= set(TOPICS)


# A python fence may name the packages it imports: ```python requires=econml.
# The example runs only when each named package is importable and is skipped
# otherwise, so the guide can show a route that needs an optional dependency.
_BLOCK_RE = re.compile(r"```python([^\n]*)\n(.*?)```", re.S)


def _blocks(topic):
    """(info, code) for each python fence of a topic."""
    return _BLOCK_RE.findall(mboostrs.agent.agent_guide(topic))


def _requires(info):
    match = re.search(r"requires=([\w,]+)", info)
    return match.group(1).split(",") if match else []


@pytest.mark.parametrize("topic", list(TOPICS))
def test_topic_has_an_example_unless_it_is_prose(topic):
    blocks = _blocks(topic)
    if topic in PROSE_TOPICS:
        assert not blocks, f"topic {topic!r} has a runnable example; remove it from PROSE_TOPICS"
    else:
        assert blocks, f"topic {topic!r} has no runnable example; add one or list it in PROSE_TOPICS"


_EXAMPLES = [
    pytest.param(topic, k, _requires(info), code, id=f"{topic}-{k}")
    for topic in TOPICS
    for k, (info, code) in enumerate(_blocks(topic))
]


@pytest.mark.parametrize("topic, k, requires, code", _EXAMPLES)
def test_topic_example_runs(topic, k, requires, code):
    missing = [name for name in requires if importlib.util.find_spec(name) is None]
    if missing:
        pytest.skip(f"the example needs {', '.join(missing)}, which is not installed")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exec(compile(code, f"agent_guide:{topic}:{k}", "exec"), {})


def test_no_guide_file_exceeds_the_size_limit():
    files = {"SKILL.md": Path(mboostrs.agent.agent_guide(path_only=True))}
    for topic in TOPICS:
        files[TOPICS[topic][0]] = Path(mboostrs.agent.agent_guide(topic, path_only=True))
    sizes = {name: len(path.read_text(encoding="utf-8")) for name, path in files.items()}
    too_long = {name: size for name, size in sizes.items() if size > GUIDE_LIMIT}
    assert not too_long, f"guide files over {GUIDE_LIMIT} characters: {too_long}"


def test_discover_topic_keeps_the_scale_documentation_within_the_limit():
    # The size guard can be met by deleting prose, so pin the fact the discover
    # topic must state: a spread model adds a `sigma` column to `predictions`.
    # The topic grew past GUIDE_LIMIT when `sigma` was documented (#589).
    text = mboostrs.agent.agent_guide("discover")
    assert "`sigma`" in text, "the discover topic no longer documents `sigma`"
    assert len(text) <= GUIDE_LIMIT, f"discover topic is {len(text)} characters"


def test_modeling_tactics_states_the_factor_by_coding():
    # A factor `by=` term alone leaves the reference level flat in the
    # covariate (#81); the topic that recommends the term must say so and
    # give the main-smooth form, within the size limit.
    text = mboostrs.agent.agent_guide("modeling-tactics")
    assert "`bbs(x) + bbs(x, by=f, df=6)`" in text
    assert "stays flat in `x`" in text
    assert len(text) <= GUIDE_LIMIT, f"modeling-tactics topic is {len(text)} characters"


def test_entry_point_stays_short_enough_to_read_whole():
    size = len(mboostrs.agent.agent_guide())
    assert size < ENTRY_LIMIT, f"SKILL.md is {size} characters; keep it under {ENTRY_LIMIT}"


def test_install_skill_copies_skill_and_topics(tmp_path):
    target = mboostrs.agent.install_skill(tmp_path / "skills")
    assert (target / "SKILL.md").read_text() == mboostrs.agent.agent_guide()
    for topic, (filename, _) in TOPICS.items():
        assert (target / "topics" / filename).read_text() == mboostrs.agent.agent_guide(topic)
    with pytest.raises(FileExistsError, match="overwrite"):
        mboostrs.agent.install_skill(tmp_path / "skills")
    assert mboostrs.agent.install_skill(tmp_path / "skills", overwrite=True) == target


def test_command_line_guide_and_install(tmp_path):
    out = subprocess.run([sys.executable, "-m", "mboostrs", "guide", "index"],
                         capture_output=True, text=True, check=True).stdout
    assert "missing-data" in out
    dest = tmp_path / "s"
    out = subprocess.run([sys.executable, "-m", "mboostrs", "skill", "install",
                          "--dest", str(dest)], capture_output=True, text=True,
                         check=True).stdout
    assert (dest / "analyzing-data-with-mboostrs" / "SKILL.md").is_file()
    assert "analyzing-data-with-mboostrs" in out


def test_autofit_surrogate_route_is_discoverable():
    # The default modelling route must be named where agents read (#213):
    # autofit, the surrogate modes, and the surrogate_used check.
    skill = mboostrs.agent.agent_guide()
    topic = mboostrs.agent.agent_guide("autofit")
    for term in ("autofit", "surrogate", "onceover_kumo", "surrogate_used"):
        assert term in skill, f"SKILL.md does not mention {term!r}"
        assert term in topic, f"autofit topic does not mention {term!r}"


def _flat(text):
    """Guide text with line wraps collapsed, for phrase assertions."""
    return re.sub(r"\s+", " ", text)


def test_intelligent_use_playbook_is_registered_routed_and_in_the_skill():
    # The playbook topic must be discoverable from every entry surface:
    # the registry/index, the autofit and predict routes, and SKILL.md's
    # spine paragraph (which also carries the cv_risk caveat).
    from mboostrs.agent_docs.routes import ROUTES

    assert "intelligent-use" in TOPICS
    assert TOPICS["intelligent-use"][0] == "intelligent-use.md"
    assert "intelligent-use" in mboostrs.agent.agent_guide("index")
    for route in ("autofit", "predict"):
        assert "intelligent-use" in ROUTES[route].topics, route
    skill = _flat(mboostrs.agent.agent_guide())
    assert '"intelligent-use"' in skill
    # The guide steers to the hypothesize-fit-diagnose-revise loop, with
    # autofit as a baseline and not the first call.
    assert "default first call" not in skill
    assert skill.index("data generating process") < skill.index("`mb.autofit` is")
    for term in ("estimand", "hypothesize", "diagnose", "revise", "baseline",
                 "candidate set", "never report `autofit` alone",
                 "nested CV", "cv_risk"):
        assert term in skill, f"SKILL.md spine does not mention {term!r}"
    topic = _flat(mboostrs.agent.agent_guide("intelligent-use"))
    for term in ("Declare the estimand", "Explore before fitting",
                 "data generating process", "Diagnose", "Revise one thing",
                 "candidate set",
                 "never `autofit` alone", "nested CV", "change-SE",
                 "deployment", "out-of-fold", "calibrat", "budget",
                 "Anti-patterns"):
        assert term in topic, f"intelligent-use topic lacks {term!r}"
    assert len(mboostrs.agent.agent_guide("intelligent-use")) <= GUIDE_LIMIT


def test_cv_risk_caveat_is_stated_where_agents_read():
    # cv_risk is conditional on a spec discovered using all labels and
    # optimistic; every surface that names it must say so, and forbid
    # comparing it with honest CV and weighting ensembles by it.
    surfaces = {
        "SKILL.md": mboostrs.agent.agent_guide(),
        "autofit": mboostrs.agent.agent_guide("autofit"),
        "golden-path": mboostrs.agent.agent_guide("golden-path"),
        "quick-reference": mboostrs.agent.agent_guide("quick-reference"),
        "intelligent-use": mboostrs.agent.agent_guide("intelligent-use"),
    }
    for name, text in surfaces.items():
        flat = _flat(text)
        assert "cv_risk" in flat, f"{name} does not mention cv_risk"
        assert "conditional" in flat, f"{name} does not call cv_risk conditional"
        assert "discovered using all" in flat, (
            f"{name} does not say the spec was discovered using all labels")
        assert "optimistic" in flat, f"{name} does not call cv_risk optimistic"
        assert "nested CV" in flat, f"{name} does not require nested CV"
        assert "ensemble" in flat, f"{name} does not forbid ensemble weighting"
    # The autofit topic carries the full statement, including the note
    # the fitted model itself exposes.
    autofit = _flat(surfaces["autofit"])
    assert "cv_risk_note" in autofit
    assert "selection diagnostic" in autofit
    assert "honest CV" in autofit


def test_areal_and_monotone_routes_are_named_where_agents_read():
    # Test #76: bmrf/bmono were reachable only by namespace probing, and
    # the Bmrf docstring stated the opposite coding convention from the
    # implementation, silently shifting every district effect.
    skill = mboostrs.agent.agent_guide()
    assert "bmrf" in skill and "bmono" in skill
    categoricals = mboostrs.agent.agent_guide("categoricals")
    for term in ("bmrf(region, K=K)", "0-based", "graph", "Laplacian",
                 "bmono", "increasing"):
        assert term in categoricals, f"categoricals topic lacks {term!r}"
    assert "0-based" in mboostrs.Bmrf.__doc__
    assert "region levels, 1-based" not in mboostrs.Bmrf.__doc__
