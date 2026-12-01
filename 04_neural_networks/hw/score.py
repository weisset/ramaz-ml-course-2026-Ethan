"""Score calculator for HW04.

Run this script to see your current score before submitting.

Usage:
    uv run python score.py                        # full report
    uv run python score.py layers                 # layer tests only
    uv run python score.py training               # training-pipeline tests only
    uv run python score.py experiments            # experiment-helper tests only
    uv run python score.py --zip                  # build hw04_submission.zip for submission
    uv run python score.py --gradescope <path>    # write Gradescope results.json
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import sys
import zipfile
from pathlib import Path
from typing import TypedDict

# Published homework and grader archives carry the shared scorer beside this file.
bundled_helper = Path(__file__).with_name("scoring.py")
if bundled_helper.is_file():
    helper_spec = importlib.util.spec_from_file_location("hw04_bundled_scoring", bundled_helper)
    if helper_spec is None or helper_spec.loader is None:
        raise ImportError(f"Cannot load bundled scoring helper: {bundled_helper}")
    scoring_helper = importlib.util.module_from_spec(helper_spec)
    helper_spec.loader.exec_module(scoring_helper)
else:
    teacher_root = str(Path(__file__).resolve().parents[2])
    sys.path.insert(0, teacher_root)
    try:
        scoring_helper = importlib.import_module("course_tools.scoring")
    finally:
        sys.path.remove(teacher_root)
ScoringError = scoring_helper.ScoringError
run_verified_pytest = scoring_helper.run_verified_pytest

# Every test in a class must pass to earn its points.
POINTS: dict[str, int] = {
    "TestDropoutTrainingMode": 6,
    "TestDropoutEvalMode": 6,
    "TestDropoutScaling": 6,
    "TestMLPArchitecture": 6,
    "TestMLPForwardShapes": 6,
    "TestTrainOneEpoch": 10,
    "TestValidate": 10,
    "TestTrainOrchestration": 10,
    "TestLoadFashionMNIST": 15,
    "TestBuildModel": 15,
}

SECTIONS: dict[str, tuple[str, list[tuple[str, str]]]] = {
    "layers": (
        "Layer tests (30 pts)",
        [
            ("TestDropoutTrainingMode", "Dropout (training mode)"),
            ("TestDropoutEvalMode", "Dropout (eval mode)"),
            ("TestDropoutScaling", "Dropout (inverted-dropout scaling)"),
            ("TestMLPArchitecture", "MLP architecture (layer composition)"),
            ("TestMLPForwardShapes", "MLP forward (output shapes)"),
        ],
    ),
    "training": (
        "Training-pipeline tests (30 pts)",
        [
            ("TestTrainOneEpoch", "train_one_epoch"),
            ("TestValidate", "validate"),
            ("TestTrainOrchestration", "train (full orchestration + early stop)"),
        ],
    ),
    "experiments": (
        "Experiment tests (30 pts)",
        [
            ("TestLoadFashionMNIST", "load_fashion_mnist"),
            ("TestBuildModel", "build_model (both configs)"),
        ],
    ),
}

# Teacher-side guard tests run separately from the scored public inventory.
EXPECTED_INVENTORY = [
    "test_network.py::TestDropoutTrainingMode::test_p_stored",
    "test_network.py::TestDropoutTrainingMode::test_shape_preserved",
    "test_network.py::TestDropoutTrainingMode::test_zeros_present_in_training",
    "test_network.py::TestDropoutTrainingMode::test_expected_zero_fraction",
    "test_network.py::TestDropoutTrainingMode::test_p_zero_returns_input",
    "test_network.py::TestDropoutTrainingMode::test_is_nn_module",
    "test_network.py::TestDropoutEvalMode::test_identity_in_eval",
    "test_network.py::TestDropoutEvalMode::test_no_zeros_added_in_eval",
    "test_network.py::TestDropoutEvalMode::test_switch_back_to_train",
    "test_network.py::TestDropoutScaling::test_nonzero_entries_scaled",
    "test_network.py::TestDropoutScaling::test_expectation_preserved",
    "test_network.py::TestDropoutScaling::test_different_p_different_scale",
    "test_network.py::TestMLPArchitecture::test_is_nn_module",
    "test_network.py::TestMLPArchitecture::test_baseline_layer_counts",
    "test_network.py::TestMLPArchitecture::test_with_dropout",
    "test_network.py::TestMLPArchitecture::test_with_batchnorm",
    "test_network.py::TestMLPArchitecture::test_linear_dimensions",
    "test_network.py::TestMLPArchitecture::test_with_both_regularizers",
    "test_network.py::TestMLPForwardShapes::test_flattens_image_input",
    "test_network.py::TestMLPForwardShapes::test_batch_size_one",
    "test_network.py::TestMLPForwardShapes::test_batch_size_32",
    "test_network.py::TestMLPForwardShapes::test_with_batchnorm_runs",
    "test_network.py::TestMLPForwardShapes::test_with_dropout_runs",
    "test_network.py::TestTrainOneEpoch::test_returns_float",
    "test_network.py::TestTrainOneEpoch::test_parameters_change",
    "test_network.py::TestTrainOneEpoch::test_sets_train_mode",
    "test_network.py::TestTrainOneEpoch::test_returns_example_weighted_mean_loss",
    "test_network.py::TestTrainOneEpoch::test_loss_decreases_over_epochs",
    "test_network.py::TestValidate::test_returns_loss_and_accuracy",
    "test_network.py::TestValidate::test_accuracy_in_unit_interval",
    "test_network.py::TestValidate::test_sets_eval_mode",
    "test_network.py::TestValidate::test_no_parameter_updates",
    "test_network.py::TestValidate::test_accuracy_counts_correct_examples",
    "test_network.py::TestValidate::test_loss_is_example_weighted",
    "test_network.py::TestValidate::test_constant_classifier_accuracy",
    "test_network.py::TestTrainOrchestration::test_history_keys",
    "test_network.py::TestTrainOrchestration::test_history_lengths",
    "test_network.py::TestTrainOrchestration::test_best_epoch_in_range",
    "test_network.py::TestTrainOrchestration::test_best_state_restored",
    "test_network.py::TestTrainOrchestration::test_early_stop_triggers",
    "test_network.py::TestTrainOrchestration::test_patience_counts_epochs_without_improvement",
    "test_network.py::TestTrainOrchestration::test_scheduler_steps",
    "test_network.py::TestLoadFashionMNIST::test_returns_three_dataloaders",
    "test_network.py::TestLoadFashionMNIST::test_split_sizes",
    "test_network.py::TestLoadFashionMNIST::test_batch_shape",
    "test_network.py::TestLoadFashionMNIST::test_labels_are_ten_classes",
    "test_network.py::TestLoadFashionMNIST::test_normalization_and_split_membership",
    "test_network.py::TestBuildModel::test_returns_three_tuple",
    "test_network.py::TestBuildModel::test_baseline_config",
    "test_network.py::TestBuildModel::test_dropout_schedule_config",
    "test_network.py::TestBuildModel::test_model_has_correct_architecture",
]

WRITEUP_POINTS = 10
AUTOGRADED_WEIGHT = 90
WRITEUP_WEIGHT = 10
SUBMISSION_FILES = ["network.py", "training.py", "analysis.py", "writeup.md"]
# Included when present so the grader can check the numbers quoted in the writeup.
OPTIONAL_SUBMISSION_FILES = ["ablation_table.txt", "ablation_curves.png"]
ZIP_NAME = "hw04_submission.zip"


class ClassResult(TypedDict):
    passed: int
    total: int
    failures: list[str]
    first_failure: str


def weighted_autograded(earned: int, possible: int) -> float:
    """Scale raw autograded points to the 90-point grade weight."""
    return round(AUTOGRADED_WEIGHT * earned / possible, 1)


def build_zip() -> None:
    """Build the submission zip with the right files at the right level."""
    missing = [name for name in SUBMISSION_FILES if not Path(name).is_file()]
    if missing:
        print("Cannot build the submission zip. Missing files:")
        for name in missing:
            print(f"  - {name}")
        raise SystemExit(
            "Run this command from your project folder (the one containing score.py), "
            "with all files present."
        )
    with zipfile.ZipFile(ZIP_NAME, "w", zipfile.ZIP_DEFLATED) as archive:
        included = SUBMISSION_FILES + [n for n in OPTIONAL_SUBMISSION_FILES if Path(n).is_file()]
        for name in included:
            archive.write(name)
    print(f"Created {ZIP_NAME} containing: {', '.join(included)}")
    absent = [n for n in OPTIONAL_SUBMISSION_FILES if not Path(n).is_file()]
    if absent:
        print(f"Note: {', '.join(absent)} not found. Run `uv run python analysis.py` first")
        print("and rebuild the zip so your writeup numbers can be checked against your run.")
    print("Follow the HW04 README to rename this file and upload it to the Drive folder.")


def class_results(report: dict, marker: str | None) -> dict[str, ClassResult]:
    """Check the scoring map and group completed tests by class."""
    section_classes = [name for _, classes in SECTIONS.values() for name, _ in classes]
    if len(section_classes) != len(POINTS) or set(section_classes) != set(POINTS):
        raise ScoringError("Scored class inventory does not match POINTS")
    selected_classes = {name for name, _ in SECTIONS[marker][1]} if marker else set(section_classes)
    expected = {node for node in EXPECTED_INVENTORY if node.split("::")[1] in selected_classes}
    if set(report["verification"]["inventory"]) != expected:
        raise ScoringError("Selected test inventory does not match the scoring section")

    results: dict[str, ClassResult] = {}
    for test in report["tests"]:
        _, name, method = test["nodeid"].split("::", 2)
        result = results.setdefault(
            name, {"passed": 0, "total": 0, "failures": [], "first_failure": ""}
        )
        result["total"] += 1
        if test["outcome"] == "passed":
            result["passed"] += 1
        else:
            result["failures"].append(method)
            if len(result["failures"]) == 1:
                result["first_failure"] = str(test["call"].get("longrepr", ""))[:1200]
    if set(results) != selected_classes:
        raise ScoringError("Executed tests do not cover all scored classes")
    return results


def earned_points(class_name: str, result: ClassResult) -> int:
    return POINTS[class_name] if result["passed"] == result["total"] else 0


def print_score(results: dict[str, ClassResult], marker: str | None, earned: int) -> None:
    print()
    print(f"{'Test class':<40} {'Status':<14} {'Points':>7}")
    print("-" * 65)
    for section, (heading, classes) in SECTIONS.items():
        if marker and marker != section:
            continue
        print(f"\n{heading}")
        for name, label in classes:
            result = results[name]
            passed, total = result["passed"], result["total"]
            status = "PASS" if passed == total else f"FAIL ({passed}/{total})"
            print(f"  {label:<38} {status:<14} {earned_points(name, result):>3}/{POINTS[name]}")
    print()
    print("-" * 65)
    possible = sum(POINTS[name] for name in results)
    if marker:
        print(f"{'Section score':<40} {earned:>3}/{possible}")
    else:
        print(f"{'TOTAL SCORE (autograded)':<40} {earned:>3}/{possible}")
        weighted = weighted_autograded(earned, possible)
        print(f"{'Weighted (90% of grade)':<40} {weighted:>5}/{AUTOGRADED_WEIGHT}")
        print(f"Writeup graded separately ({WRITEUP_POINTS} raw pts, {WRITEUP_WEIGHT}% of grade).")
    print()


def write_gradescope_results(results: dict[str, ClassResult], output: Path, earned: int) -> None:
    tests = []
    for _, classes in SECTIONS.values():
        for name, label in classes:
            result = results[name]
            passed, total = result["passed"], result["total"]
            detail = f"All {passed} test(s) passed."
            if result["failures"]:
                failures = ", ".join(result["failures"][:5])
                detail = f"{passed}/{total} test(s) passed.\nFailing: {failures}"
                if result["first_failure"]:
                    detail += f"\n\n{result['first_failure']}"
            tests.append(
                {
                    "score": earned_points(name, result),
                    "max_score": POINTS[name],
                    "name": label,
                    "output": detail,
                    "visibility": "visible",
                }
            )

    possible = sum(POINTS.values())
    weighted = weighted_autograded(earned, possible)
    data = {
        "score": weighted,
        "output": (
            f"Raw autograded score: {earned}/{possible}\n"
            f"Scaled to {AUTOGRADED_WEIGHT}% of the grade: "
            f"{AUTOGRADED_WEIGHT} x ({earned}/{possible}) = {weighted}/{AUTOGRADED_WEIGHT}\n"
            f"(writeup graded separately, worth {WRITEUP_WEIGHT}% of the grade)"
        ),
        "tests": tests,
    }
    output.write_text(json.dumps(data, indent=2))
    print(f"Wrote {output}  (raw {earned}/{possible} -> {weighted}/{AUTOGRADED_WEIGHT})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score HW04 or build the submission zip.")
    parser.add_argument("marker", nargs="?", choices=tuple(SECTIONS))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--zip", action="store_true")
    modes.add_argument("--gradescope", type=Path, metavar="PATH")
    modes.add_argument("--verification-json", type=Path, metavar="PATH", help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.gradescope or args.verification_json
    if args.marker and (args.zip or output):
        parser.error("A section can only be selected when printing a local score.")
    if args.zip:
        build_zip()
        return
    if output:
        output.unlink(missing_ok=True)

    try:
        report = run_verified_pytest(EXPECTED_INVENTORY, args.marker)
        results = class_results(report, args.marker)
    except ScoringError as exc:
        print(f"Scoring could not complete: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc

    earned = sum(earned_points(name, result) for name, result in results.items())
    if args.gradescope:
        write_gradescope_results(results, args.gradescope, earned)
    elif args.verification_json:
        possible = sum(POINTS.values())
        receipt = dict(
            report["verification"],
            raw_score=earned,
            raw_max=possible,
            weighted_score=weighted_autograded(earned, possible),
            classes=results,
        )
        args.verification_json.write_text(json.dumps(receipt, indent=2))
    else:
        print_score(results, args.marker, earned)


if __name__ == "__main__":
    main()
