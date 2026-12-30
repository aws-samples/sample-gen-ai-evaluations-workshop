"""Offline tests for validate_judge.py. No AWS, no model."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import validate_judge as vj  # noqa: E402


@pytest.fixture(scope="module")
def pairs():
    return vj.load_pairs(vj.DEFAULT_PAIRS)


@pytest.fixture(scope="module")
def score_module():
    if not vj.DEFAULT_SCORE.exists():
        pytest.skip("score.py not found next to this module")
    try:
        return vj.load_score(vj.DEFAULT_SCORE)
    except ImportError as error:
        pytest.skip(f"score.py needs Python 3.11 or later ({error})")


def perfect(pair):
    return pair["label"]


def test_metrics_confusion_counts():
    m = vj.metrics([True, True, False, False], [True, False, True, False])
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (1, 1, 1, 1)
    assert m["accuracy"] == 0.5 and m["precision"] == 0.5 and m["recall"] == 0.5 and m["f1"] == 0.5


def test_metrics_precision_is_none_without_positive_answers():
    m = vj.metrics([True, False], [False, False])
    assert m["precision"] is None and m["recall"] == 0.0 and m["f1"] == 0.0


def test_repeat_stats_flip_rate_and_majority():
    labels = [True, False, True]
    runs = [[True, False, True], [True, True, False], [True, False, False]]
    s = vj.repeat_stats(labels, runs)
    assert s["unstable"] == [1, 2] and s["flip_rate"] == round(2 / 3, 4)
    assert s["majority"] == [True, False, False]
    assert s["stable_wrong"] == []


def test_repeat_stats_finds_answers_that_are_stably_wrong():
    s = vj.repeat_stats([True, False], [[False, False], [False, False]])
    assert s["stable_wrong"] == [0] and s["flip_rate"] == 0.0


def test_flip_rate_needs_more_than_one_run():
    assert vj.repeat_stats([True], [[True]])["flip_rate"] is None


def test_kappa_values():
    assert vj.kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert vj.kappa([True, False, True, False], [False, True, False, True]) == -1.0
    assert vj.kappa([True, True], [True, True]) is None


def test_pairs_file_is_well_formed(pairs):
    assert len(pairs) == len({p["id"] for p in pairs}) >= 20
    assert {p["label"] for p in pairs} == {True, False}
    assert {p["category"] for p in pairs} <= set(vj.CATEGORIES)
    by_finding = {}
    for p in pairs:
        by_finding.setdefault(p["finding"], set()).add(p["reference"])
    assert all(len(refs) == 1 for refs in by_finding.values())


def test_load_pairs_rejects_bad_input(tmp_path):
    base = {"id": "a", "label": True, "category": "terse", "reference": "r", "agent": "a",
            "path": "p.py", "line_start": 1, "line_end": 1}
    bad = Path(tmp_path) / "bad.json"
    bad.write_text(json.dumps({"pairs": [{**base, "label": "yes"}]}))
    with pytest.raises(ValueError):
        vj.load_pairs(bad)
    bad.write_text(json.dumps({"pairs": [base, base]}))
    with pytest.raises(ValueError):
        vj.load_pairs(bad)
    bad.write_text(json.dumps({"pairs": [{k: v for k, v in base.items() if k != "agent"}]}))
    with pytest.raises(ValueError):
        vj.load_pairs(bad)


def test_perfect_judge_scores_one(pairs):
    runs = vj.run_judge(pairs, perfect, 3)
    result = vj.build_result(pairs, _named(perfect, "perfect"), runs)
    s = result["summary"]
    assert s["majority"]["all"]["accuracy"] == 1.0 and s["stability"]["flip_rate"] == 0.0
    assert vj.compare(result, result)["kappa"] == 1.0


def test_always_yes_judge_has_recall_one_and_low_precision(pairs):
    runs = vj.run_judge(pairs, lambda p: True, 1)
    m = vj.summarize(pairs, runs)["per_run"][0]["all"]
    positives = sum(p["label"] for p in pairs)
    assert m["recall"] == 1.0 and m["precision"] == round(positives / len(pairs), 4)


def test_noisy_judge_is_repeatable_per_seed_and_flips(pairs):
    first = vj.run_judge(pairs, vj.noisy_judge(perfect, 0.3, seed=7), 5)
    second = vj.run_judge(pairs, vj.noisy_judge(perfect, 0.3, seed=7), 5)
    assert first == second
    assert vj.repeat_stats([p["label"] for p in pairs], first)["flip_rate"] > 0


def test_baseline_judge_accepts_an_exact_copy_and_rejects_unrelated_text():
    judge = vj.baseline_judge()
    same = {"reference": "The guard misses a hash comment prefix.", "agent": "The guard misses a hash comment prefix."}
    other = {"reference": "The guard misses a hash comment prefix.", "agent": "Logging lacks request identifiers."}
    assert judge(same) is True and judge(other) is False


def test_cli_run_writes_a_result_file(tmp_path, capsys):
    out = Path(tmp_path) / "baseline.json"
    assert vj.main(["run", "--judge", "baseline", "--runs", "2", "--out", str(out)]) == 0
    data = json.loads(out.read_text())
    assert data["runs"] == 2 and len(data["pairs"]) == data["n_pairs"]
    assert "Flip rate" in capsys.readouterr().out


def test_cli_compare_reports_agreement(tmp_path, capsys):
    a, b = Path(tmp_path) / "a.json", Path(tmp_path) / "b.json"
    vj.main(["run", "--judge", "baseline", "--runs", "1", "--out", str(a)])
    vj.main(["run", "--judge", "baseline", "--threshold", "0.6", "--runs", "1", "--out", str(b)])
    capsys.readouterr()
    assert vj.main(["compare", str(a), str(b)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n_shared"] == len(vj.load_pairs(vj.DEFAULT_PAIRS)) and 0 <= out["agreement"] <= 1


def test_cli_reports_a_missing_pairs_file(tmp_path, capsys):
    assert vj.main(["run", "--pairs", str(Path(tmp_path) / "none.json")]) == 1
    assert "error:" in capsys.readouterr().err


def test_adapter_builds_the_graders_own_findings_with_unique_ids(pairs, score_module):
    seen = set()
    for pair in pairs:
        oracle, agent = vj.findings_for(score_module, pair)
        assert oracle.id == agent.index == pair["idx"]
        assert oracle.locations[0].contains(agent.path, agent.line)
        seen.add(oracle.id)
    assert len(seen) == len(pairs)


def test_adapter_passes_the_pair_through_a_recorded_judge(pairs, score_module):
    decisions = {(p["idx"], p["idx"]): p["label"] for p in pairs}
    judge = vj.pair_judge(score_module, score_module.RecordedJudge(decisions))
    assert [judge(p) for p in pairs] == [p["label"] for p in pairs]


def test_report_shows_the_live_judge_details(pairs):
    judge = _named(perfect, "live")
    runs = vj.run_judge(pairs, judge, 1)
    extra = {"model": "m1", "votes": 3, "region": "us-east-1", "calls": 90,
             "split_vote_rate": 0.25, "temperature_sent": None}
    text = vj.report(vj.build_result(pairs, judge, runs, extra))
    assert "Model: m1" in text and "votes per pair: 3" in text
    assert "Model calls: 90" in text and "split-vote rate: 0.25" in text
    assert "temperature sent: no" in text


def test_report_shows_the_temperature_when_it_was_sent(pairs):
    judge = _named(perfect, "live")
    runs = vj.run_judge(pairs, judge, 1)
    extra = {"model": "m1", "votes": 3, "region": "r", "calls": 3, "split_vote_rate": 0.0, "temperature_sent": 0.0}
    assert "temperature sent: 0.0" in vj.report(vj.build_result(pairs, judge, runs, extra))


def test_report_has_no_live_lines_for_the_baseline(pairs):
    judge = _named(perfect, "baseline-overlap")
    text = vj.report(vj.build_result(pairs, judge, vj.run_judge(pairs, judge, 1)))
    assert "Model calls" not in text and "split-vote" not in text


def _named(fn, name):
    fn.info = {"name": name}
    return fn


def test_compare_keeps_both_answers_when_both_judges_share_a_name(pairs):
    judge = _named(perfect, "live")
    first = vj.build_result(pairs, judge, vj.run_judge(pairs, perfect, 1), {"model": "m1"})
    second = vj.build_result(pairs, judge, vj.run_judge(pairs, lambda p: not p["label"], 1), {"model": "m2"})
    out = vj.compare(first, second)
    assert len(out["disagreements"]) == len(pairs)
    for entry in out["disagreements"]:
        assert entry["first"] == entry["label"] and entry["second"] == (not entry["label"])
    assert out["first"]["model"] == "m1" and out["second"]["model"] == "m2"


def test_metrics_report_tnr_next_to_tpr():
    m = vj.metrics([True, True, False, False, False], [True, False, True, False, False])
    assert m["tpr"] == m["recall"] == 0.5
    assert m["tnr"] == round(2 / 3, 4)
    assert vj.metrics([True], [True])["tnr"] is None


def test_report_shows_tpr_and_tnr(pairs):
    judge = _named(perfect, "baseline-overlap")
    text = vj.report(vj.build_result(pairs, judge, vj.run_judge(pairs, lambda p: True, 1)))
    assert "| run | accuracy | TPR (recall) | TNR | precision | F1 |" in text
    assert "TPR (recall) 1.00, TNR 0.00" in text
