"""Mizan evaluation: task lists and the summaries (no mteb needed)."""

import json

import pytest

from turkish_distill.eval import mizan


def test_task_lists_split_the_fourteen_tasks_into_nine_independent_and_five_shared():
    assert len(mizan.TASK_CATEGORIES) == 14 and len(mizan.INDEPENDENT_TASKS) == 9
    assert set(mizan.INDEPENDENT_TASKS) | set(mizan.SHARED_WITH_TRMTEB) == set(mizan.TASK_CATEGORIES)
    assert not set(mizan.INDEPENDENT_TASKS) & set(mizan.SHARED_WITH_TRMTEB)
    from turkish_distill.eval import trmteb

    shared_in_trmteb = {t for t in mizan.TASK_CATEGORIES if t in trmteb.TASK_CATEGORIES}
    # the tasks Mizan shares with TR-MTEB by name (TurHistQuAD is TR-MTEB's TQuAD under another name)
    assert shared_in_trmteb == set(mizan.SHARED_WITH_TRMTEB) - {"TurHistQuadRetrieval"}
    from turkish_distill.benchmark_texts import MIZAN_FILES

    assert {"mteb/sib200", "PaDaS-Lab/webfaq-retrieval", "mteb/sts22-crosslingual-sts"} <= set(MIZAN_FILES)


def fake_scores(value, missing=()):
    return {t: {"score": value + i, "split": "test", "file": "x"} for i, t in enumerate(mizan.TASK_CATEGORIES) if t not in missing}


def test_summaries_report_the_leaderboard_score_and_the_independent_mean():
    s = mizan.summarize_scores(fake_scores(50.0))
    assert s["complete"] and s["num_tasks"] == 14
    per_task = s["per_task"]
    assert s["mean_independent"] == pytest.approx(sum(per_task[t] for t in mizan.INDEPENDENT_TASKS) / 9)
    assert s["mean_shared"] == pytest.approx(sum(per_task[t] for t in mizan.SHARED_WITH_TRMTEB) / 5)
    cats = {c: [per_task[t] for t in per_task if mizan.TASK_CATEGORIES[t] == c] for c in mizan.CATEGORY_ORDER}
    assert s["mean_type"] == pytest.approx(sum(sum(v) / len(v) for v in cats.values()) / 5)  # mean of the task-type means
    partial = mizan.summarize_scores(fake_scores(50.0, missing=("STS22.v2",)))
    assert not partial["complete"] and partial["mean_independent"] is None and partial["missing_tasks"] == ["STS22.v2"]
    assert "INCOMPLETE" in mizan.format_table({"m": partial}) and f"{s['mean_task']:.2f}" in mizan.format_table({"m": s})


def test_results_are_read_like_trmteb_results(tmp_path):
    result = {"task_name": "XNLIV2", "scores": {"test": [{"main_score": 0.61, "hf_subset": "tr"}]}}
    (tmp_path / "XNLIV2.json").write_text(json.dumps(result), encoding="utf-8")
    assert mizan.summarize_dir(tmp_path)["per_task"] == {"XNLIV2": pytest.approx(61.0)}


def test_run_evaluation_validates_its_arguments_before_importing_mteb(tmp_path):
    with pytest.raises(ValueError, match="unknown Mizan tasks"):
        mizan.run_evaluation("some/model", tmp_path, task_names=["NotATask"])
    with pytest.raises(ValueError, match="dtype"):
        mizan.run_evaluation("some/model", tmp_path, dtype="int8")


def test_transformers_5_alias_for_mteb():
    from types import SimpleNamespace

    new_style = SimpleNamespace(AutoModelForImageTextToText=object())  # transformers 5: the old name is gone
    assert mizan.patch_transformers_for_mteb(new_style) is True and new_style.AutoModelForVision2Seq is new_style.AutoModelForImageTextToText
    old_style = SimpleNamespace(AutoModelForVision2Seq="old")  # transformers 4: nothing to do
    assert mizan.patch_transformers_for_mteb(old_style) is False and old_style.AutoModelForVision2Seq == "old"
    assert mizan.patch_transformers_for_mteb(SimpleNamespace()) is False  # neither name: leave it to mteb's own error


def test_http_sessions_get_a_larger_header_limit_once():
    created = []

    class Session:
        def __init__(self, *args, **kwargs):
            created.append(kwargs)

    assert mizan.allow_long_http_headers(Session, limit=1234) is True
    Session(timeout=5)
    assert created[-1] == {"timeout": 5, "max_field_size": 1234, "max_line_size": 1234}
    Session(max_field_size=99)  # an explicit value of the caller wins
    assert created[-1]["max_field_size"] == 99 and created[-1]["max_line_size"] == 1234
    assert mizan.allow_long_http_headers(Session, limit=1234) is False  # not wrapped a second time


def test_torchvision_placeholder_for_datasets():
    from types import SimpleNamespace

    io = SimpleNamespace()
    assert mizan.patch_torchvision_for_datasets(io) is True
    assert isinstance(io.VideoReader, type)  # datasets only uses it in an isinstance check
    assert mizan.patch_torchvision_for_datasets(io) is False  # not replaced a second time
    existing = SimpleNamespace(VideoReader=int)
    assert mizan.patch_torchvision_for_datasets(existing) is False and existing.VideoReader is int


def test_paper_protocol_reproduces_the_aggregates_of_the_advisors_paper():
    # Yuce et al. 2027, Tables 15-17, Vanilla + 50 GB + 1GB-Instruct: retrieval 73.87, classification 72.65,
    # family-macro 73.26, task-macro 73.02
    values = dict(zip(mizan.PAPER_RETRIEVAL + mizan.PAPER_CLASSIFICATION,
                      [96.65, 59.25, 65.70, 67.45, 73.29, 80.90, 77.35, 63.99, 80.30, 65.26]))
    s = mizan.summarize_paper_scores({t: {"score": v, "split": "test", "file": "x"} for t, v in values.items()})
    assert s["retrieval_avg"] == pytest.approx(73.87, abs=0.005) and s["classification_avg"] == pytest.approx(72.65, abs=0.006)
    assert s["family_macro"] == pytest.approx(73.26, abs=0.006) and s["task_macro"] == pytest.approx(73.01, abs=0.006)
    partial = mizan.summarize_paper_scores({"XQuADRetrieval": {"score": 90.0, "split": "test", "file": "x"}})
    assert partial["task_macro"] is None and "TurkishConstitutionalCourtViolation" in partial["missing_tasks"]
    assert set(mizan.PAPER_RETRIEVAL + mizan.PAPER_CLASSIFICATION) - set(mizan.TASK_CATEGORIES) == set(mizan.EXTRA_TASKS)


def test_extra_task_is_accepted_by_name_and_builds_with_mteb_138(tmp_path):
    with pytest.raises(ValueError, match="unknown extra task"):
        mizan.extra_task("Nope")
    with pytest.raises(ValueError, match="dtype"):  # the court task passes the task-name check
        mizan.run_evaluation("some/model", tmp_path, task_names=["TurkishConstitutionalCourtViolation"], dtype="int8")
    mteb = pytest.importorskip("mteb")
    if not str(mteb.__version__).startswith("1.38"):
        pytest.skip("the extra task is written for mteb 1.38")
    task = mizan.extra_task("TurkishConstitutionalCourtViolation")
    assert task.metadata.name == "TurkishConstitutionalCourtViolation" and task.metadata.main_score == "accuracy"


def test_task_prompt_names_are_checked_before_importing_mteb(tmp_path):
    with pytest.raises(ValueError, match="unknown keys"):
        mizan.run_evaluation(model="x", output_dir=tmp_path, task_prompt_names={"NotACategory": "sts"})
