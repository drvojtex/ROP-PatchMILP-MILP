import numpy as np
import pytest

from rop_patchmilp_milp.analysis import early_rop_statistics as stats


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


def test_patient_bootstrap_keeps_four_folds_paired(tmp_path, monkeypatch):
    import json

    from rop_patchmilp_milp.early_rop_report import metrics

    monkeypatch.setattr(stats, "RESAMPLES", 120)
    models = {}
    for model in stats.MODELS:
        folds = []
        for fold in stats.FOLDS:
            folder = tmp_path / model / f"fold_{fold}"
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
            testing_descriptive={k: dict(mean=overall[k]) for k in stats.CLASSIFICATION_METRICS},
        )
    results = stats.ropvl_statistics(tmp_path, models, np.random.default_rng(42))
    assert len(results) == 5 and all(r["delta"] > 0 for r in results)
    assert all(r["p_holm"] >= r["p"] for r in results)
    models["mil"]["folds"][0]["testing"]["auroc"] = 0
    with pytest.raises(ValueError, match="selection"):
        stats.ropvl_statistics(tmp_path, models, np.random.default_rng(42))
