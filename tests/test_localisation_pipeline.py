"""Exercise the CPU localisation pipeline with paired synthetic masks."""

import json

import cv2
import numpy as np
import pytest
import torch

from rop_patchmilp_milp import early_rop_cv as cv
from rop_patchmilp_milp.analysis import early_rop350_eval as evaluation
from rop_patchmilp_milp.analysis.rop_method_labels import METHOD_NAMES


def test_localisation_shards_resume_and_merge(tmp_path, initial_weights, monkeypatch):
    root = tmp_path / "input"
    out = tmp_path / "output"
    name = "IMAGES_001.png"
    # Identical RGB in two partitions with different reference masks.
    # Restrict the field to keep the graph small on CPU.
    retina = np.zeros((720, 720, 3), np.uint8)
    retina[260:394] = (150, 80, 40)
    retina[350:356, 250:470] = (180, 160, 40)
    counts = {"train": {"line": 1}, "test": {"fiber": 1}}
    monkeypatch.setattr(evaluation, "EXPECTED_COUNTS", counts)
    for split, y, code in [("train", 350, 64), ("test", 370, 192)]:
        for folder in ("images", "labels"):
            (root / folder / split).mkdir(parents=True)
        mask = np.zeros(retina.shape[:2], np.uint8)
        mask[y : y + 6, 250:470] = code
        assert cv2.imwrite(str(root / "images" / split / name), retina[..., ::-1])
        assert cv2.imwrite(str(root / "labels" / split / name), mask)

    def run(*stage):
        argv = [
            "localise",
            "--dataset",
            str(root),
            "--classification-root",
            str(tmp_path),
            "--output",
            str(out),
            "--shards",
            "2",
            "--threads",
            str(torch.get_num_threads()),
        ]
        monkeypatch.setattr("sys.argv", argv + list(stage))
        evaluation.main()

    run("--preflight")
    selected = {"mobile": {"threshold": 0.0}, "mil": {"threshold": 1.0}}
    cv.write_json(tmp_path / "selection.json", selected)
    models = {k: cls().eval().requires_grad_(False) for k, cls in cv.MODELS.items()}
    monkeypatch.setattr(evaluation, "load_selected", lambda root, k: (models[k], selected[k]))
    monkeypatch.setitem(evaluation.SSPLAIN_SETTINGS, "max_iteration", 1)
    monkeypatch.setattr(cv2, "setNumThreads", lambda threads: None)
    run("--shard", "0")
    assert not (out / "cases/test").exists()
    run("--shard", "1")
    monkeypatch.setattr(evaluation, "evaluate_case", lambda *args: pytest.fail("recomputed shard"))
    run("--shard", "0")
    run("--merge")

    result = json.loads((out / "rop350.json").read_text())
    assert result["selection"] == selected
    assert result["summary"]["all350"]["rop_detected"] == {"mobile": 2, "mil": 0}
    assert result["summary"]["line_ridge"]["images"] == result["summary"]["fiber"]["images"] == 1
    assert result["method_sources"]["current"] == "patch_mil"
    assert result["method_sources"]["mobile"] == "full_image_mobile"
    for row in result["records"]:
        assert set(row["results"]) == METHOD_NAMES.keys()
        for control in ("fixed_eight", "length_matched"):
            for budget, scores in row[control]["metrics"].items():
                assert all(score["pixels"] <= row["budgets"][budget] for score in scores.values())
        with np.load(out / "cases" / row["split"] / "IMAGES_001.npz") as archive:
            annotation = np.unpackbits(archive["annotation"], axis=1).astype(bool)
            for key, scores in row["results"].items():
                prediction = np.unpackbits(archive[key], axis=1).astype(bool)
                assert prediction.sum() == scores["pixels"]
                iou = (prediction & annotation).sum() / (prediction | annotation).sum()
                assert iou == pytest.approx(scores["iou"])

    with (
        np.load(out / "cases/train/IMAGES_001.npz") as first,
        np.load(out / "cases/test/IMAGES_001.npz") as second,
    ):
        assert not np.array_equal(first["annotation"], second["annotation"])
        for method in METHOD_NAMES:
            np.testing.assert_array_equal(first[method], second[method])


def test_reject_unmatched_annotation_names(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "EXPECTED_COUNTS", {"test": {"ridge": 1}})
    for folder, name in [("images", "IMAGES_001.png"), ("labels", "IMAGES_002.png")]:
        directory = tmp_path / folder / "test"
        directory.mkdir(parents=True)
        (directory / name).touch()
    with pytest.raises(ValueError, match="image/annotation pairs"):
        evaluation.dataset_cases(tmp_path)
