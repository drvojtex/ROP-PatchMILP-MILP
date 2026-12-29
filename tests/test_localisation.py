import cv2
import numpy as np
import pytest
import torch

from rop_patchmilp_milp.analysis import early_rop350_eval as evaluation
from rop_patchmilp_milp.analysis.attribution import top_fraction
from rop_patchmilp_milp.analysis.graph_localisation import (
    extend_trace,
    graph_mask_from_boxes,
    secondary_trace,
    soft_top8_mask,
    trace_single_box,
)
from rop_patchmilp_milp.analysis.mask_metrics import evaluate_mask
from rop_patchmilp_milp.analysis.path_selection import greedy_path, mask_for_budget, ranked_pixels
from rop_patchmilp_milp.analysis.ssplain_vendor import ssplain
from rop_patchmilp_milp.mil_path_ilp import solve_path


def test_overlap_and_field_specificity():
    lesion = np.array([[1, 1, 0], [0, 0, 0]], bool)
    mask = np.array([[1, 0, 1], [0, 0, 0]], bool)
    field = np.array([[1, 1, 1], [1, 0, 0]], bool)
    m = evaluate_mask(mask, lesion, field)
    assert m["iou"] == pytest.approx(1 / 3)
    assert m["f1"] == m["sensitivity"] == m["field_specificity"] == 0.5
    assert m["specificity"] == 0.75
    assert evaluate_mask(np.zeros_like(mask), lesion, field)["iou"] == 0


def test_annotation_codes(tmp_path):
    path = tmp_path / "annotation.png"
    assert cv2.imwrite(str(path), np.array([[0, 64], [0, 0]], np.uint8))
    mask, name = evaluation.read_lesion(path, (8, 8))
    assert name == "line" and mask.sum() == 16
    assert cv2.imwrite(str(path), np.array([[0, 64], [128, 0]], np.uint8))
    with pytest.raises(ValueError, match="codes"):
        evaluation.read_lesion(path, (8, 8))


def test_positive_pixels_and_area_cap():
    field = np.ones((10, 10), bool)
    values = np.arange(100).reshape(field.shape)
    field[-1, -1] = False
    mask = top_fraction(values, field)
    assert mask.sum() == 5 and values[mask].min() == 94 and not mask[-1, -1]
    assert not top_fraction(-values, field).any()


def test_path_constraints_and_reward():
    pos = np.array([[100, 100], [176, 100], [252, 100], [600, 600]])
    scores = np.array([3.0, 3.0, 3.0, 3.0])
    field = np.ones((720, 720), bool)
    path, status = solve_path(pos, scores, field, 112)
    assert status["status"] == 0 and set(path) == {0, 1, 2}
    assert all(abs(a - b) == 1 for a, b in zip(path[:-1], path[1:], strict=True))
    capped, _ = solve_path(pos, scores, field, 112, max_boxes=2)
    assert len(capped) == 2
    assert len(greedy_path(pos, scores, 8)) == 3
    with pytest.raises(ValueError, match="bonus"):
        solve_path(pos, scores, field, 112, node_bonus=np.array([-1, 1, 1, 1]))
    with pytest.raises(ValueError, match="at least"):
        solve_path(pos, scores, field, 112, max_boxes=0)


def test_singleton_and_joint_trace():
    field = np.ones((720, 720), bool)
    wave = np.zeros(field.shape, np.float32)
    wave[345:355, 100:400] = 1
    pos = np.array([[150, 350], [226, 350], [302, 350]])
    scores = np.array([3.0, 3.0, 3.0])
    assert trace_single_box(wave, field, pos[0]).any()
    assert trace_single_box(np.zeros_like(wave), field, pos[0]) is None
    mask, path, solver = graph_mask_from_boxes(pos, scores, wave, field, singleton_trace=True)
    assert solver["traced_pixels"] and mask[350, 200]
    assert not mask[100, 200]
    extended, *_ = soft_top8_mask(pos, scores, wave, field, 8, 0.2)
    assert np.all(extended[mask])
    ranked = ranked_pixels(wave, field, path)
    assert mask_for_budget(ranked, field.shape, 40).sum() == 40
    budgets, controls = evaluation.ablation_masks(pos, scores, wave, field, path, solver)
    for control in controls.values():
        for key, masks in control["masks"].items():
            for candidate in masks.values():
                assert candidate.sum() <= budgets[key]


def test_secondary_trace_requires_two_distinct_crops_and_one_connected_ridge():
    positions = np.array([[140, 180], [216, 180], [500, 300]])
    field = np.ones((720, 720), bool)
    core = np.zeros_like(field)
    wave = np.zeros(field.shape, np.float32)
    wave[178:183, 120:240] = 0.9
    wave[200:205, 120:145] = 1.0  # Brighter, but confined to the first crop.
    ranked = [2, 0, 1]
    mask, pair = secondary_trace(positions, ranked, core, wave, field)
    assert pair == positions[:2].tolist()
    assert mask[180, 120:240].all() and not mask[202].any()

    # Two disconnected fragments cannot corroborate a singleton.
    core[:, 170:180] = True
    mask, pair = secondary_trace(positions, ranked, core, wave, field)
    assert not mask.any() and not pair


def test_trace_extension_respects_budget_and_field():
    wave = np.zeros((100, 100), np.float32)
    wave[50, 10:95] = 1.0
    wave[35, 10:25] = 1.0
    core = np.zeros_like(wave, bool)
    core[50, 10] = True
    roi = np.ones_like(core)
    extended = extend_trace(core, roi, wave)
    assert extended[50, 10:25].all()
    assert not extended[35].any() and not extended[50, 90]
    roi[:, 20:22] = False
    assert not extend_trace(core, roi, wave)[:, 20:].any()
    assert np.array_equal(extend_trace(core, roi, wave * 0.1), core)


def test_ssplain_cpu():
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(4 * 8 * 8, 2)).eval()
    x = torch.linspace(0, 1, 4 * 8 * 8).reshape(4, 8, 8)
    heat = ssplain(x, model, label=1, max_iteration=2)
    assert heat.shape == (8, 8) and torch.isfinite(heat).all()


def test_merge_cohorts_and_reject_stale_shards(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(
        evaluation,
        "EXPECTED_COUNTS",
        {"train": {"line": 1, "ridge": 1, "retinal_detachment": 1}, "test": {"fiber": 1}},
    )
    monkeypatch.setattr(evaluation, "summarize_pair", lambda rows, key, cap: len(rows))
    cases = []
    for split, counts in evaluation.EXPECTED_COUNTS.items():
        folder = tmp_path / "cases" / split
        folder.mkdir(parents=True)
        for kind in counts:
            cases.append((split, f"{kind}.png"))
            score = dict(iou=0.25, f1=0.4, sensitivity=0.5, field_specificity=0.99, pixels=10)
            record = dict(
                image=f"{kind}.png",
                split=split,
                lesion=kind,
                selection_sha256="hash",
                schema_version=1,
                results={"current": score},
                predicted_rop={"mil": True, "mobile": False},
                budgets={"2.5": 10},
            )
            (folder / f"{kind}.json").write_text(json.dumps(record))
            np.savez(folder / f"{kind}.npz", annotation=np.zeros((1, 1)))
    report = evaluation.collect(tmp_path, cases, "hash")
    assert report["summary"]["line_ridge_fiber"]["images"] == 3
    assert report["summary"]["line_ridge"]["images"] == 2
    assert report["summary"]["all350"]["images"] == 4
    with pytest.raises(ValueError, match="Stale"):
        evaluation.collect(tmp_path, cases, "wrong")


def test_mask_overlay_uses_packed_bits(tmp_path, retina, monkeypatch):
    from rop_patchmilp_milp.analysis import figures

    image = tmp_path / "image.png"
    assert cv2.imwrite(str(image), retina[..., ::-1])
    archive = tmp_path / "masks.npz"
    lesion = np.zeros((720, 720), bool)
    lesion[100, 100:102] = True
    pred = np.roll(lesion, 1, axis=1)
    np.savez(archive, annotation=np.packbits(lesion, axis=-1), current=np.packbits(pred, axis=-1))
    output = tmp_path / "figures" / "overlay.png"
    monkeypatch.setattr("sys.argv", ["overlay", str(archive), str(image), str(output)])
    figures.main()
    overlay = cv2.imread(str(output))[..., ::-1]
    assert overlay[100, 100:103].tolist() == [[232, 77, 122], [146, 255, 90], [17, 196, 231]]
    with pytest.raises(ValueError, match="method"):
        figures.mask_overlay(archive, image, "missing", output)
