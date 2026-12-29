import hashlib
import io
import json

import numpy as np
import pytest
import torch

from rop_patchmilp_milp import early_rop_cv as cv
from rop_patchmilp_milp import early_rop_precompute as cache
from rop_patchmilp_milp import early_rop_train as training
from rop_patchmilp_milp import weights
from rop_patchmilp_milp.analysis.attribution import RawMobileNet, RawPatchMIL, gradcams
from rop_patchmilp_milp.early_rop_model import MobileNetV3Small, PatchMIL
from rop_patchmilp_milp.early_rop_report import (
    external_normal_report,
    metrics,
    threshold_by_balanced_accuracy,
)


def test_hash_verification(initial_weights):
    weights.main()
    initial_weights.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="hash mismatch"):
        PatchMIL()


def test_download_installs_only_verified_weights(tmp_path, monkeypatch):
    dest = tmp_path / "weights" / "model.pth"
    payload = b"synthetic model"
    monkeypatch.setattr(weights, "MOBILE_WEIGHTS", dest)
    monkeypatch.setattr(weights, "MOBILE_SHA256", hashlib.sha256(payload).hexdigest())
    responses = iter([b"incomplete", payload])
    monkeypatch.setattr(weights, "urlopen", lambda url, timeout: io.BytesIO(next(responses)))
    with pytest.raises(ValueError, match="hash mismatch"):
        weights.main()
    assert not list(dest.parent.iterdir())
    weights.main()
    assert dest.read_bytes() == payload
    weights.main()  # A verified file must be reusable offline.


@pytest.mark.parametrize("cls", [MobileNetV3Small, PatchMIL])
def test_pretrained_stem_and_frozen_blocks(initial_weights, cls):
    model = cls().train()
    state = torch.load(initial_weights, weights_only=True)
    stem = model.features[0][0]
    torch.testing.assert_close(stem.weight[:, :3], state["features.0.0.weight"])
    assert torch.count_nonzero(stem.weight[:, 3]) == 0
    assert stem.weight.requires_grad and not any(
        p.requires_grad for p in model.features[1].parameters()
    )
    assert all(
        not layer.training
        for layer in model.features.modules()
        if isinstance(layer, torch.nn.BatchNorm2d)
    )
    with pytest.raises(ValueError, match="wavelet"):
        x = torch.zeros(1, 3, 112, 112)
        model(x if cls == MobileNetV3Small else {"patches": [x], "positions": [[[56, 56]]]})


@pytest.mark.parametrize("n", [1, 6, 14])
def test_topk_logmeanexp_and_gradients(initial_weights, n):
    model = PatchMIL().eval()
    crops = torch.randn(n, 4, 112, 112, requires_grad=True)
    out = model({"patches": [crops], "positions": [[[i, 0] for i in range(n)]]}, explain=True)
    items = out["explanations"][0]["top_patches"]
    chosen = [i for i in items if i["used_in_aggregation"]]
    assert len(chosen) == min(8, n)
    scores = np.array([i["patch_logit"] for i in chosen])
    expected = 0.2 * np.log(np.exp(scores / 0.2).mean())
    assert out["fused"].item() == pytest.approx(expected, abs=1e-6)
    assert sum(i["weight_within_top8"] for i in items) == pytest.approx(1)
    out["fused"].sum().backward()
    active = {i["anchor_index"] for i in chosen}
    assert all(not crops.grad[j].any() for j in set(range(n)) - active)


def test_attribution_adapters(initial_weights, retina):
    mobile = MobileNetV3Small().eval()
    mil = PatchMIL().eval()
    wave = np.zeros((720, 720), np.float32)
    raw = torch.tensor(np.dstack((retina.astype(np.float32) / 255, wave)).transpose(2, 0, 1))[None]
    p, cams = gradcams(mobile, retina, wave)
    assert p == pytest.approx(RawMobileNet(mobile)(raw).softmax(1)[0, 1].item(), abs=1e-6)
    assert cams[12][0].shape == wave.shape
    assert np.isfinite(cams[12][0]).all()
    wrapper = RawPatchMIL(mil)
    field = np.zeros_like(wave, bool)
    field[56, 56] = True
    wrapper.set_field(field)
    with torch.no_grad():
        prediction = wrapper(raw)
    x = raw.requires_grad_()
    output = wrapper(x)
    torch.testing.assert_close(output, prediction)
    output[0, 1].backward()
    assert x.grad[:, :, :112, :112].any()
    assert not x.grad[:, :, 112:, :].any()


def test_threshold_and_external_specificity():
    rows = [
        dict(label=int(i > 1), patient_key=str(i), prob_rop=p)
        for i, p in enumerate([0.1, 0.4, 0.6, 0.8])
    ]
    threshold = threshold_by_balanced_accuracy(rows)
    assert threshold == 0.6
    assert metrics(rows, threshold)["confusion_matrix"] == [[2, 0], [0, 2]]
    with pytest.raises(ValueError, match="Validation"):
        threshold_by_balanced_accuracy(rows[:2])
    external = [
        dict(
            row,
            source="timkovic",
            device="D1",
            mixed_patient_history=False,
            image=str(i),
            label=0,
            patient_key=str(i // 2),
        )
        for i, row in enumerate(rows)
    ]
    result = external_normal_report(external, threshold)["overall"]
    assert result["false_positives"] == 2 and result["false_positive_patients"] == 1
    assert result["patient_specificity"] == 0.5


def test_real_cpu_training_and_reports(initial_weights, cohort, tmp_path, monkeypatch):
    root, manifest = cohort
    cache.shard(root, 0, 1)
    cache.audit(root)
    monkeypatch.setattr(training, "SPLIT", manifest)
    monkeypatch.setattr(
        "sys.argv",
        [
            "train",
            "--variant",
            "mobile",
            "--data-root",
            str(root),
            "--device",
            "cpu",
            "--workers",
            "0",
            "--epochs",
            "1",
            "--output-root",
            str(tmp_path / "out"),
        ],
    )
    training.main()
    folder = tmp_path / "out/mobile/fold_0"
    report = json.loads((folder / "results.json").read_text())
    assert report["best_epoch"] == 1
    assert "external_normal_test" not in report
    assert report["testing"]["overall"]["threshold"] == report["validation"]["overall"]["threshold"]
    assert len(report["testing"]["image_predictions"]) == 8
    assert len(report["testing"]["patient_predictions"]) == 4
    with pytest.raises(FileExistsError):
        training.main()


def test_select_folds_and_reject_tampering(initial_weights, cohort, tmp_path, monkeypatch):
    root, manifest = cohort
    monkeypatch.setattr(cv, "SPLIT", manifest)
    test = [r for r in cache.rows() if r.get("bin") == 4]
    for variant, cls in cv.MODELS.items():
        state = cls().state_dict()
        for fold in cv.FOLDS:
            folder = tmp_path / variant / f"fold_{fold}"
            folder.mkdir(parents=True)
            data = dict(
                variant=variant,
                fold=fold,
                split_sha256=cv.sha256(manifest),
                grid_version=cv.GRID_VERSION,
                wavelet_version=cv.WAVELET_VERSION,
            )
            torch.save(dict(data, epoch=1, model=state), folder / "best.pth")
            metrics = {
                k: 0.7
                for k in ("auroc", "auprc", "sensitivity", "specificity", "balanced_accuracy", "f1")
            }
            metrics.update(auroc=0.9 if fold in (1, 2) else 0.8, threshold=0.5)
            cv.write_json(
                folder / "results.json",
                dict(
                    data,
                    best_epoch=1,
                    threshold=0.5,
                    validation={"overall": metrics},
                    testing=dict(
                        overall=metrics, image_predictions=test, rop_sensitivity_by_stage={}
                    ),
                ),
            )
    rows = cache.rows()
    for index, row in enumerate(rows):
        if row["source"] == "timkovic":
            cache.shard(root, index, len(rows))
    monkeypatch.setattr(
        "sys.argv",
        [
            "select",
            "--root",
            str(tmp_path),
            "--data-root",
            str(root),
            "--device",
            "cpu",
            "--workers",
            "0",
        ],
    )
    cv.main()
    selection = json.loads((tmp_path / "selection.json").read_text())
    external = json.loads((tmp_path / "timkovic.json").read_text())
    for variant in cv.MODELS:
        model, selected = cv.load_selected(tmp_path, variant)
        assert selected["fold"] == 1 and not model.training
        report = external["models"][variant]
        assert report["selected"] == selected
        assert report["overall"]["threshold"] == selected["threshold"]
        assert report["overall"]["patients"] == report["overall"]["images"] == 2
        assert report["pure_dg0_patient_subset"]["patients"] == 1
        assert set(report["by_device"]) == {"D1", "D2"}
    (tmp_path / "mil/fold_1/best.pth").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="changed"):
        cv.load_selected(tmp_path, "mil")
    selection["models"]["mobile"]["selected"]["checkpoint"] = "../other.pth"
    cv.write_json(tmp_path / "selection.json", selection)
    with pytest.raises(ValueError, match="path"):
        cv.load_selected(tmp_path, "mobile")
