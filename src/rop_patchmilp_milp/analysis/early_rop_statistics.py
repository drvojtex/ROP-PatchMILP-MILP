"""Reproduce the full-study paired tests from the exported run reports.

Classifier differences are Patch MIL minus Global MobileNet in percentage points.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

SEED = 20261127
RESAMPLES = 200_000
BATCH_SIZE = 2_000
MODELS = ("mobile", "mil")
FOLDS = (0, 1, 2, 3)
CLASSIFICATION_METRICS = ("auroc", "sensitivity", "specificity", "balanced_accuracy", "f1")
ROP350_GROUPS = {
    "line_ridge_fiber": ({"line", "ridge", "fiber"}, 300),
    "line_ridge": ({"line", "ridge"}, 200),
    "fiber": ({"fiber"}, 100),
}
OVERLAP_REFERENCES = (
    "top8",
    "mil_ssplain",
    "mobile",
    "mobile_top5",
    "ssplain",
    "top8_boxes",
    "ilp",
    "greedy_fixed_eight_2.5",
)


def index_records(records, key):
    indexed = {row[key]: row for row in records}
    if len(indexed) != len(records):
        raise ValueError(f"Duplicate {key} in run report")
    return indexed


def batch_sizes():
    for start in range(0, RESAMPLES, BATCH_SIZE):
        yield min(BATCH_SIZE, RESAMPLES - start)


def effect(delta, bootstrap, p):
    return {
        "delta": float(100 * delta),
        "ci": (100 * np.quantile(bootstrap, [0.025, 0.975])).tolist(),
        "p": float(p),
    }


def holm(rows, *, output="p_holm"):
    previous = 0.0
    for rank, row in enumerate(sorted(rows, key=lambda row: row["p"])):
        previous = min(1.0, max(previous, (len(rows) - rank) * row["p"]))
        row[output] = previous
    return rows


def sign_flip(differences, rng):
    """Test a paired sum, holding the number and size of the blocks fixed."""
    differences = differences[differences != 0]
    count = len(differences)
    if count == 0:
        return 1.0
    observed = abs(differences.sum())
    if count <= 19:
        signs = (np.arange(2**count)[:, None] >> np.arange(count)) & 1
        return np.mean(np.abs((2 * signs - 1) @ differences) >= observed - 1e-12)

    extreme = 0
    for size in batch_sizes():
        signs = rng.integers(0, 2, size=(size, count), dtype=np.int8)
        extreme += np.sum(np.abs((2 * signs - 1) @ differences) >= observed - 1e-12)
    return (extreme + 1) / (RESAMPLES + 1)


def exact_mcnemar(wins, losses):
    if wins + losses == 0:
        return 1.0
    return binomtest(wins, wins + losses, 0.5).pvalue


def fixed_test_predictions(classification_root, models):
    scores = {}
    decisions = {}
    case_labels = None
    for model in MODELS:
        model_scores = []
        thresholds = []
        for fold, selected_fold in zip(FOLDS, models[model]["folds"], strict=True):
            path = classification_root / model / f"fold_{fold}" / "results.json"
            testing = json.loads(path.read_text(encoding="utf-8"))["testing"]
            if selected_fold["fold"] != fold or testing["overall"] != selected_fold["testing"]:
                raise ValueError(f"Fixed-test report does not match checkpoint selection: {path}")
            records = index_records(testing["image_predictions"], "image")
            labels = {image: (row["patient_key"], row["label"]) for image, row in records.items()}
            if case_labels is None:
                case_labels = labels
            if labels != case_labels:
                raise ValueError(
                    f"Patient or diagnosis mismatch between fixed-test reports: {path}"
                )
            model_scores.append([records[image]["prob_rop"] for image in case_labels])
            thresholds.append(selected_fold["threshold"])
        scores[model] = np.asarray(model_scores)
        decisions[model] = scores[model] >= np.asarray(thresholds)[:, None]
    patients, labels = zip(*case_labels.values(), strict=True)
    return np.asarray(patients), np.asarray(labels), scores, decisions


def ropvl_statistics(classification_root, models, rng):
    patient_keys, labels, scores, decisions = fixed_test_predictions(classification_root, models)
    patient_index = np.unique(patient_keys, return_inverse=True)[1]
    n_patients = int(patient_index.max()) + 1
    if (len(labels), n_patients) != (287, 170) or set(labels) != {0, 1}:
        raise ValueError("Expected the ROP-VL fixed test with 287 images from 170 patients")
    positive = labels == 1
    negative = ~positive
    counts = np.stack(
        [np.bincount(patient_index[mask], minlength=n_patients) for mask in (positive, negative)],
        axis=1,
    )
    auc_difference = np.zeros((n_patients, n_patients))
    predicted_positive = {}
    for model, direction in (("mobile", -1), ("mil", 1)):
        fold_counts = []
        for fold in FOLDS:
            pos_scores = scores[model][fold, positive]
            neg_scores = scores[model][fold, negative]
            # A tied positive/negative score contributes half to empirical AUROC.
            pair_scores = (pos_scores[:, None] > neg_scores).astype(float)
            pair_scores += 0.5 * (pos_scores[:, None] == neg_scores)
            expected_auc = models[model]["folds"][fold]["testing"]["auroc"]
            if abs(pair_scores.mean() - expected_auc) >= 1e-12:
                raise ValueError(f"AUROC mismatch for {model} fold {fold}")
            np.add.at(
                auc_difference,
                (patient_index[positive][:, None], patient_index[negative]),
                pair_scores * direction / len(FOLDS),
            )
            fold_counts.append(
                np.stack(
                    [
                        np.bincount(
                            patient_index[mask & decisions[model][fold]], minlength=n_patients
                        )
                        for mask in (positive, negative)
                    ],
                    axis=1,
                )
            )
        predicted_positive[model] = np.concatenate(fold_counts, axis=1)

    def contrasts(weights):
        # A replicate uses identical patient multiplicities in all folds and both models.
        class_totals = weights @ counts
        if (class_totals == 0).any():
            raise ValueError("Both ROP-VL classes are needed in each bootstrap replicate")
        auc = np.sum((weights @ auc_difference) * weights, axis=1) / np.prod(class_totals, axis=1)
        metrics = {}
        n_pos, n_neg = class_totals.T[:, :, None]
        for model in MODELS:
            positives = (weights @ predicted_positive[model]).reshape(-1, len(FOLDS), 2)
            true_pos, false_pos = positives[:, :, 0], positives[:, :, 1]
            sensitivity = true_pos / n_pos
            specificity = 1 - false_pos / n_neg
            balanced_accuracy = 0.5 * (sensitivity + specificity)
            f1 = 2 * true_pos / (n_pos + true_pos + false_pos)
            metrics[model] = np.stack(
                [value.mean(axis=1) for value in (sensitivity, specificity, balanced_accuracy, f1)],
                axis=1,
            )
        return np.column_stack([auc, metrics["mil"] - metrics["mobile"]])

    observed = contrasts(np.ones((1, n_patients)))[0]
    probabilities = np.full(n_patients, 1 / n_patients)
    bootstrap = np.concatenate(
        [contrasts(rng.multinomial(n_patients, probabilities, size=size)) for size in batch_sizes()]
    )
    tests = []
    for metric, delta, draws in zip(CLASSIFICATION_METRICS, observed, bootstrap.T, strict=True):
        expected = (
            models["mil"]["testing_descriptive"][metric]["mean"]
            - models["mobile"]["testing_descriptive"][metric]["mean"]
        )
        if abs(delta - expected) >= 1e-12:
            raise ValueError(f"Fixed-test {metric} differs from the checkpoint selection report")
        extreme = np.sum(np.abs(draws - delta) >= abs(delta) - 1e-14)
        tests.append(dict(metric=metric, **effect(delta, draws, (extreme + 1) / (RESAMPLES + 1))))
    return holm(tests)


def timkovic_statistics(classification_root, models, rng):
    report = json.loads((classification_root / "timkovic.json").read_text(encoding="utf-8"))[
        "models"
    ]
    mobile, mil = [index_records(report[model]["image_predictions"], "image") for model in MODELS]
    if mobile.keys() != mil.keys() or any(
        row["patient_key"] != mil[image]["patient_key"]
        or row["label"] != 0
        or mil[image]["label"] != 0
        for image, row in mobile.items()
    ):
        raise ValueError("Expected paired Timkovic DG0 predictions for the same normal images")
    patient_keys, patient_index = np.unique(
        [row["patient_key"] for row in mobile.values()], return_inverse=True
    )
    n_patients = len(patient_keys)
    if (len(mobile), n_patients) != (2_980, 135):
        raise ValueError("Expected 2,980 Timkovic DG0 images from 135 patients")

    image_decisions, patient_decisions = [], []
    for model, records in zip(MODELS, (mobile, mil), strict=True):
        threshold = report[model]["overall"]["threshold"]
        if (
            report[model]["selected"] != models[model]["selected"]
            or threshold != models[model]["selected"]["threshold"]
        ):
            raise ValueError(f"Timkovic DG0 did not use the selected ROP-VL checkpoint for {model}")
        image_decisions.append(
            np.array([records[image]["prob_rop"] >= threshold for image in mobile], int)
        )
        patients = index_records(report[model]["patient_predictions"], "patient_key")
        if set(patients) != set(patient_keys):
            raise ValueError(
                f"Timkovic DG0 patient predictions do not match the image report for {model}"
            )
        patient_decisions.append(
            np.array([patients[key]["pred_any_rop_max"] for key in patient_keys], int)
        )

    # A reduction in false positives is an increase in specificity (MIL minus MobileNet).
    image_counts = np.bincount(patient_index)
    image_gains = np.bincount(patient_index, weights=image_decisions[0] - image_decisions[1])
    patient_gains = patient_decisions[0] - patient_decisions[1]
    probabilities = np.full(n_patients, 1 / n_patients)
    draws = []
    for size in batch_sizes():
        weights = rng.multinomial(n_patients, probabilities, size=size)
        draws.append(
            np.column_stack(
                [
                    (weights @ image_gains) / (weights @ image_counts),
                    (weights @ patient_gains) / n_patients,
                ]
            )
        )
    image_bootstrap, patient_bootstrap = np.concatenate(draws).T
    return holm(
        [
            dict(
                metric="specificity",
                **effect(
                    image_gains.sum() / image_counts.sum(),
                    image_bootstrap,
                    sign_flip(image_gains, rng),
                ),
            ),
            dict(
                metric="patient_specificity",
                **effect(
                    patient_gains.mean(),
                    patient_bootstrap,
                    exact_mcnemar(int((patient_gains > 0).sum()), int((patient_gains < 0).sum())),
                ),
            ),
        ]
    )


def paired_image_effect(differences, rng, *, binary=False):
    bootstrap = np.concatenate(
        [
            differences[rng.integers(len(differences), size=(size, len(differences)))].mean(axis=1)
            for size in batch_sizes()
        ]
    )
    if binary:
        wins = int((differences > 0).sum())
        losses = int((differences < 0).sum())
        return dict(
            win=wins,
            loss=losses,
            **effect(differences.mean(), bootstrap, exact_mcnemar(wins, losses)),
        )
    return effect(differences.mean(), bootstrap, sign_flip(differences, rng))


def extended_vs_greedy(cohorts, rng):
    """Exploratory ROP350 contrasts, extended minus the shared eight-patch greedy run."""
    reference = "greedy_fixed_eight_2.5"
    metrics = ("f1", "sensitivity", "field_specificity", "miss_rate")
    tests = []
    for group, cohort in cohorts.items():
        pairs = [(r["results"]["current"], r["results"][reference]) for r in cohort]
        for metric in metrics:
            binary = metric == "miss_rate"
            if binary:
                # Positive differences here indicate MORE misses with extended.
                differences = np.array([int(a["iou"] == 0) - int(b["iou"] == 0) for a, b in pairs])
            else:
                differences = np.array([a[metric] - b[metric] for a, b in pairs])
            result = paired_image_effect(differences, rng, binary=binary)
            if binary:
                result["extended_only_miss"] = result.pop("win")
                result["greedy_only_miss"] = result.pop("loss")
            tests.append(dict(group=group, n=len(cohort), key=reference, metric=metric, **result))

    # Each endpoint has three contrasts (overall, line/ridge, fiber).
    for metric in metrics:
        holm([row for row in tests if row["metric"] == metric])
    # Preserve the initial joint adjustment to show sensitivity to family choice.
    return holm(tests, output="p_holm_all_12")


def rop350_statistics(path, selection_contents, selection, rng):
    report = json.loads(path.read_text(encoding="utf-8"))
    if (
        report["selection_sha256"] != sha256(selection_contents).hexdigest()
        or report["selection"] != selection
    ):
        raise ValueError(
            "ROP350 and the selected classification checkpoints must come from the same run"
        )
    records = report["records"]
    if len(records) != 350 or len({(row["split"], row["image"]) for row in records}) != 350:
        raise ValueError("Expected one ROP350 result per image and source split")
    cohorts = {}
    for group, (lesions, size) in ROP350_GROUPS.items():
        cohorts[group] = [row for row in records if row["lesion"] in lesions]
        if len(cohorts[group]) != size:
            raise ValueError(f"Expected {size} ROP350 cases for {group}")

    overlap = []
    for group, cohort in cohorts.items():
        for reference in OVERLAP_REFERENCES:
            iou, f1 = np.array(
                [
                    [
                        row["results"]["current"][metric] - row["results"][reference][metric]
                        for metric in ("iou", "f1")
                    ]
                    for row in cohort
                ]
            ).T
            overlap.append(
                dict(
                    group=group,
                    key=reference,
                    name=report["method_labels"][reference],
                    n=len(cohort),
                    delta_f1=float(100 * f1.mean()),
                    **paired_image_effect(iou, rng),
                )
            )

    ablation = []
    for group, cohort in cohorts.items():
        for control in ("length_matched", "fixed_eight"):
            methods = [row[control]["metrics"]["2.5"] for row in cohort]
            iou = np.array([pair["milp"]["iou"] - pair["greedy"]["iou"] for pair in methods])
            ablation.append(dict(group=group, control=control, **paired_image_effect(iou, rng)))

    detection, misses = [], []
    for group, cohort in cohorts.items():
        differences = np.array(
            [
                int(row["predicted_rop"]["mil"]) - int(row["predicted_rop"]["mobile"])
                for row in cohort
            ]
        )
        detection.append(dict(group=group, **paired_image_effect(differences, rng, binary=True)))
    for group, cohort in cohorts.items():
        differences = np.array(
            [
                int(row["results"]["current"]["iou"] == 0) - int(row["results"]["top8"]["iou"] == 0)
                for row in cohort
            ]
        )
        misses.append(dict(group=group, **paired_image_effect(differences, rng, binary=True)))

    return dict(
        localisation=holm(overlap),
        ablation=holm(ablation),
        detection=holm(detection),
        misses=holm(misses),
        # Restart at the exploratory analysis seed without changing any original draws.
        extended_vs_greedy=extended_vs_greedy(cohorts, np.random.default_rng(SEED)),
    )


def study_statistics(runs_root):
    classification_root = runs_root / "classification"
    selection_contents = (classification_root / "selection.json").read_bytes()
    selection = json.loads(selection_contents)
    models = selection["models"]
    rng = np.random.default_rng(SEED)
    # ROP-VL and Timkovic share a random stream. The ROP350 analysis starts
    # a new stream at the same seed to preserve the published draw order.
    return dict(
        seed=SEED,
        n_resamples=RESAMPLES,
        classification=ropvl_statistics(classification_root, models, rng),
        timkovic=timkovic_statistics(classification_root, models, rng),
        **rop350_statistics(
            runs_root / "localisation" / "rop350.json",
            selection_contents,
            selection,
            np.random.default_rng(SEED),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs", type=Path, default=Path("runs"), help="Directory containing the saved run reports"
    )
    args = parser.parse_args()
    try:
        result = json.dumps(study_statistics(args.runs), indent=2, allow_nan=False)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    print(result)


if __name__ == "__main__":
    main()
