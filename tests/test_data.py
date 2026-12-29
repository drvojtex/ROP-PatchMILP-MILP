import json

import numpy as np
import pytest

from rop_patchmilp_milp import early_rop_precompute as cache
from rop_patchmilp_milp.data.make_stage123_split import make_split, scan
from rop_patchmilp_milp.early_rop_data import RetinaDataset, collate
from rop_patchmilp_milp.early_rop_geometry import anchors, crop_patches
from rop_patchmilp_milp.vessels.support import visible_field
from rop_patchmilp_milp.vessels.wavelet_sobel import model_heatmap_from_rgb


def test_patient_bins_and_external_independence(cohort):
    root, manifest = cohort
    spec = json.loads(manifest.read_text())
    assert spec == make_split(root)
    assert len(spec["samples"]) == 40
    assert len(spec["external_normal_test"]) == 2
    assert spec["external_normal_test_summary"]["mixed_history_images"] == 1
    for fold in spec["folds"]:
        samples = spec["samples"]
        train = {r["patient_key"] for r in samples if r["bin"] in fold["train_bins"]}
        val = {r["patient_key"] for r in samples if r["bin"] == fold["validation_bin"]}
        test = {r["patient_key"] for r in samples if r["bin"] == 4}
        assert not train & val and not train & test and not test & val
        assert len(train | val | test) == 20
    cache.audit(root, check_cache=False)
    spec["folds"][0]["train_bins"] = [0, 1, 2]
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="bins"):
        cache.audit(root, check_cache=False)


def test_reject_leakage_and_unsafe_manifest(cohort):
    root, manifest = cohort
    spec = json.loads(manifest.read_text())
    sample = spec["samples"][0]
    sample["bin"] = (sample["bin"] + 1) % 5
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="leakage"):
        cache.audit(root, check_cache=False)
    sample["image"] = "../input.png"
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="Unsafe"):
        cache.rows()


def test_bad_patient_id(cohort):
    root, _ = cohort
    (root / "ROP-VL/images/Normal/invalid.png").touch()
    with pytest.raises(ValueError, match="patient ID"):
        scan(root)


def test_field_and_wavelet(retina):
    field = visible_field(retina)
    assert field[360, 360] and not field[0, 0]
    cue = model_heatmap_from_rgb(retina)
    assert cue.dtype == np.float32 and cue.shape == field.shape
    assert 0 <= cue.min() and cue.max() <= 1 and cue.max() > 0.5
    assert not cue[~field].any()
    assert not model_heatmap_from_rgb(np.full_like(retina, 80)).any()
    with pytest.raises(ValueError, match="visible"):
        model_heatmap_from_rgb(np.zeros_like(retina))
    with pytest.raises(ValueError, match="uint8"):
        model_heatmap_from_rgb(retina.astype(float))


def test_lattice_and_alignment():
    xy = anchors()
    assert xy.shape == (85, 2)
    assert xy[:2].tolist() == [[56, 56], [132, 56]]
    assert xy[9].tolist() == [94, 123]
    image = np.zeros((720, 720, 4), np.float32)
    image[56, 56] = [1, 2, 3, 4]
    assert np.array_equal(crop_patches(image, xy[:1])[0, 56, 56], image[56, 56])
    with pytest.raises(ValueError):
        crop_patches(image[..., :3])


def test_cached_inputs_and_corruption(cohort):
    root, _ = cohort
    row = cache.rows()[0]
    image, cue = cache.paths(root, row)
    cache.shard(root, 0, len(cache.rows()))
    assert cache.valid_wavelet(image, cue)
    full = RetinaDataset(root, [row], "mobile")[0]["image"].numpy()
    mil = RetinaDataset(root, [row], "mil")[0]
    assert 0 < len(mil["positions"]) < 85
    x, y = mil["positions"][0]
    np.testing.assert_array_equal(
        mil["patches"][0].numpy(), full[:, y - 56 : y + 56, x - 56 : x + 56]
    )
    assert len(collate([mil, mil])["patches"]) == 2
    np.save(cue, np.array([np.nan]))
    assert not cache.valid_wavelet(image, cue)
    with pytest.raises(ValueError, match="Invalid wavelet"):
        RetinaDataset(root, [row], "mobile")[0]
    cache.shard(root, 0, len(cache.rows()))
    image.touch()
    assert not cache.valid_wavelet(image, cue)


def test_precompute_cli_checks_manifest_and_repairs_only_its_shard(
    cohort, initial_weights, monkeypatch, capsys
):
    root, manifest = cohort

    def run(*options):
        monkeypatch.setattr("sys.argv", ["prepare", "--data-root", str(root), *options])
        cache.main()

    run("--check-manifest")
    assert "Manifest SHA-256" in capsys.readouterr().out
    with pytest.raises(FileNotFoundError, match="cache"):
        run("--audit")
    rows = cache.rows()
    image, wave = cache.paths(root, rows[0])
    _, other = cache.paths(root, rows[1])
    shard = ["--shard", "0", "--shards", str(len(rows))]
    run(*shard)
    assert cache.valid_wavelet(image, wave) and not other.exists()
    wave.with_suffix(".json").write_text("{")
    assert not cache.valid_wavelet(image, wave)
    run(*shard)
    assert cache.valid_wavelet(image, wave)
    capsys.readouterr()
    run(*shard)
    assert "generated=0, checked=1" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        run("--shard", "4", "--shards", "4")
    assert exc.value.code == 2
    spec = json.loads(manifest.read_text())
    spec["folds"][0]["test_bin"] = 0
    manifest.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="five-bin"):
        run("--check-manifest")


def test_input_errors_do_not_create_cached_features(cohort, monkeypatch):
    root, _ = cohort
    rows = cache.rows()
    image, wave = cache.paths(root, rows[0])
    data = RetinaDataset(root, rows, "mil")
    with pytest.raises(FileNotFoundError, match="npy"):
        data[0]
    monkeypatch.setattr(
        cache.wavelet_sobel, "model_heatmap_from_rgb", lambda rgb: np.full(rgb.shape[:2], np.nan)
    )
    with pytest.raises(ValueError, match="Invalid wavelet"):
        cache.shard(root, 0, len(rows))
    image.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Unreadable image"):
        cache.shard(root, 0, len(rows))
    image.unlink()
    with pytest.raises(FileNotFoundError):
        cache.shard(root, 0, len(rows))
    with pytest.raises(FileNotFoundError):
        data[0]
    with pytest.raises(ValueError, match="cohort"):
        cache.audit(root, check_cache=False)
    assert not wave.exists() and not wave.with_suffix(".json").exists()


def test_rotations_apply_to_all_channels(cohort, monkeypatch):
    root, _ = cohort
    row = cache.rows()[0]
    cache.shard(root, 0, len(cache.rows()))
    original = RetinaDataset(root, [row], "mobile")[0]["image"].numpy()
    monkeypatch.setattr(np.random, "randint", lambda n: 1)
    monkeypatch.setattr(np.random, "uniform", lambda *a: 1)
    rotated = RetinaDataset(root, [row], "mobile", augment=True)[0]["image"].numpy()
    np.testing.assert_array_equal(rotated, np.rot90(original, axes=(1, 2)))


def test_reproduction_guard(cohort, monkeypatch):
    from rop_patchmilp_milp.data.make_stage123_split import main

    root, manifest = cohort
    prior = manifest.read_bytes()
    monkeypatch.setattr(
        "sys.argv", ["split", "--data-root", str(root), "--verify-study", "--output", str(manifest)]
    )
    with pytest.raises(SystemExit):
        main()
    assert manifest.read_bytes() == prior
