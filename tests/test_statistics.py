import json
from hashlib import sha256

import numpy as np
import pytest

from rop_patchmilp_milp.analysis import early_rop_statistics as stats
from rop_patchmilp_milp.early_rop_report import external_normal_report, metrics


def test_paired_statistics_and_holm():
    rng = np.random.default_rng(42)
    assert stats.sign_flip(np.zeros(4), rng) == 1
    assert stats.sign_flip(np.array([1.0, 1.0, 1.0, 0.0]), rng) == 0.25
    assert stats.exact_mcnemar(0, 0) == 1
    assert stats.exact_mcnemar(3, 0) == 0.25
    adjusted = stats.holm([{"p": p} for p in [0.03, 0.01, 0.025]])
    assert [r["p_holm"] for r in adjusted] == pytest.approx([0.05, 0.03, 0.05])
    with pytest.raises(ValueError, match="Duplicate"):
        stats.index_records([{"id": 1}, {"id": 1}], "id")


def test_monte_carlo_reproducibility(monkeypatch):
    monkeypatch.setattr(stats, "RESAMPLES", 300)
    monkeypatch.setattr(stats, "BATCH_SIZE", 64)
    assert list(stats.batch_sizes()) == [64, 64, 64, 64, 44]
    data = np.linspace(-0.1, 0.3, 32)
    a = stats.paired_image_effect(data, np.random.default_rng(5))
    b = stats.paired_image_effect(data, np.random.default_rng(5))
    assert a == b
    assert a["delta"] == pytest.approx(10)
    assert a["ci"][0] < a["delta"] < a["ci"][1]
    assert 0 < a["p"] <= 1


@pytest.fixture
def classification_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(stats, "RESAMPLES", 120)
    root = tmp_path / "classification"
    models = {}
    for model in stats.MODELS:
        folds = []
        for fold in stats.FOLDS:
            folder = root / model / f"fold_{fold}"
            folder.mkdir(parents=True)
            rows = []
            for i in range(287):
                y = i % 2
                prob = 0.8 if y else 0.2
                if model == "mobile" and i % 3 == 0:
                    prob = 1 - prob
                rows.append(dict(image=str(i), patient_key=str(i % 170), label=y, prob_rop=prob))
            overall = metrics(rows, 0.5)
            (folder / "results.json").write_text(
                json.dumps({"testing": dict(overall=overall, image_predictions=rows)})
            )
            folds.append(dict(fold=fold, threshold=0.5, testing=overall))
        models[model] = dict(
            folds=folds,
            selected=folds[0],
            testing_descriptive={k: dict(mean=overall[k]) for k in stats.CLASSIFICATION_METRICS},
        )
    (root / "selection.json").write_text(json.dumps({"models": models}))
    return root, models


def test_patient_bootstrap_keeps_four_folds_paired(classification_reports):
    root, models = classification_reports
    results = stats.ropvl_statistics(root, models, np.random.default_rng(42))
    assert len(results) == 5 and all(r["delta"] > 0 for r in results)
    assert all(r["p_holm"] >= r["p"] for r in results)
    models["mil"]["folds"][0]["testing"]["auroc"] = 0
    with pytest.raises(ValueError, match="selection"):
        stats.ropvl_statistics(root, models, np.random.default_rng(42))


@pytest.fixture
def study_reports(tmp_path, classification_reports):
    """Synthetic predictions with the same cohort sizes as the report schema."""
    root, models = classification_reports
    reports = {}
    for model in stats.MODELS:
        # Two false positives for one patient, exactly at the decision threshold.
        rows = [
            dict(
                image=str(i),
                patient_key=str(i % 135),
                label=0,
                device="D1",
                source="timkovic",
                mixed_patient_history=False,
                prob_rop=0.5 if model == "mobile" and i in (0, 135) else 0.1,
            )
            for i in range(2980)
        ]
        if model == "mil":
            rows.reverse()
        reports[model] = dict(
            selected=models[model]["selected"], **external_normal_report(rows, 0.5)
        )
    (root / "timkovic.json").write_text(json.dumps({"models": reports}))

    hit = dict(iou=0.5, f1=2 / 3, sensitivity=1.0, field_specificity=0.8)
    miss = dict(iou=0.0, f1=0.0, sensitivity=0.0, field_specificity=1.0)
    cases = []
    for i, kind in enumerate(
        ["line"] * 100 + ["ridge"] * 100 + ["fiber"] * 100 + ["retinal_detachment"] * 50
    ):
        baseline = miss if kind == "line" else hit
        scores = dict.fromkeys(stats.OVERLAP_REFERENCES, baseline)
        scores["current"] = hit
        cases.append(
            dict(
                split="test",
                image=str(i),
                lesion=kind,
                results=scores,
                predicted_rop={"mobile": i != 0, "mil": True},
                length_matched={"metrics": {"2.5": {"milp": hit, "greedy": hit}}},
                fixed_eight={"metrics": {"2.5": {"milp": hit, "greedy": baseline}}},
            )
        )
    selection = (root / "selection.json").read_bytes()
    report = dict(
        selection=json.loads(selection),
        selection_sha256=sha256(selection).hexdigest(),
        records=cases,
        method_labels={k: k for k in stats.OVERLAP_REFERENCES},
    )
    folder = tmp_path / "localisation"
    folder.mkdir()
    (folder / "rop350.json").write_text(json.dumps(report))
    return tmp_path


def test_study_cli_paired_effects_and_cohorts(study_reports, monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["statistics", "--runs", str(study_reports)])
    stats.main()
    result = json.loads(capsys.readouterr().out)
    image, patient = result["timkovic"]
    assert image["delta"] == pytest.approx(200 / 2980)
    assert patient["delta"] == pytest.approx(100 / 135)
    assert image["p"] == patient["p"] == 1
    assert len(result["localisation"]) == 3 * len(stats.OVERLAP_REFERENCES)
    for row in result["localisation"]:
        expected = {"line_ridge_fiber": 50 / 3, "line_ridge": 25, "fiber": 0}
        assert row["delta"] == pytest.approx(expected[row["group"]])
        assert row["p"] <= row["p_holm"] <= 1
    controls = {(r["control"], r["group"]): r for r in result["ablation"]}
    assert controls["length_matched", "line_ridge"]["delta"] == 0
    assert controls["fixed_eight", "line_ridge"]["delta"] == 25
    assert [r["win"] for r in result["detection"]] == [1, 1, 0]
    assert [r["loss"] for r in result["misses"]] == [100, 100, 0]
    misses = [r for r in result["extended_vs_greedy"] if r["metric"] == "miss_rate"]
    assert [r["greedy_only_miss"] for r in misses] == [100, 100, 0]
    assert all(r["extended_only_miss"] == 0 for r in misses)


def test_reject_unpaired_patients_and_stale_selection(study_reports, monkeypatch, capsys):
    root = study_reports / "classification"
    path = root / "timkovic.json"
    report = json.loads(path.read_text())
    report["models"]["mil"]["image_predictions"][0]["patient_key"] = "wrong"
    path.write_text(json.dumps(report))
    monkeypatch.setattr("sys.argv", ["statistics", "--runs", str(study_reports)])
    with pytest.raises(SystemExit) as exc:
        stats.main()
    assert exc.value.code == 2 and "paired Timkovic" in capsys.readouterr().err
    selection = (root / "selection.json").read_bytes()
    with pytest.raises(ValueError, match="same run"):
        stats.rop350_statistics(
            study_reports / "localisation/rop350.json",
            selection + b" ",
            json.loads(selection),
            np.random.default_rng(42),
        )
