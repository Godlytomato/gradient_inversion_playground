"""Generate the complete attack x defense x model validation sweep.

For ResNet lower-bound defenses, estimate Jacobian variation on a
Softplus-smoothed surrogate while leaving the actual attack model unchanged.
"""

from itertools import product
from pathlib import Path

from run_def import best_selection_description, function_package
from validation.generator import generate_run, save_yaml
from validation.registries.registry_builder import build_registries
from validation.validator import validate_compatibility, validate_run

TARGET_MSE = 0.02
RUN_TAG = "run_1"
OUTPUT_DIR = Path("schedule")
CHECKPOINTS = {
    "lenet5": "checkpoints/lenet5_cifar10.pt",
    "resnet18": "checkpoints/resnet18_cifar10.pt",
}


def main():
    presets = build_registries()
    for checkpoint in CHECKPOINTS.values():
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(checkpoint)
    generated = 0

    for trained, attack, defense, model, dataset in product(
        [False, True],
        presets["attacks"].values(),
        presets["defenses"].values(),
        [presets["models"]["resnet18"],presets["models"]["lenet5"]],
        [presets["datasets"]["cifar10"]],
    ):
        validate_compatibility(attack, defense, model, dataset)
        description = generate_run(
            attack, defense, model, dataset, target=TARGET_MSE,
            success_policies=[function_package("target_mse", {"threshold": TARGET_MSE})],
            fail_policies=[
                function_package("no_improvement", {
                    "metric": "mse", "patience": 200, "minimum_change": 1e-4,
                }),
                function_package("max_iterations", {"limit": attack.max_iterations}),
            ],
            best_selection=best_selection_description("mse", "minimize"),
        )
        prefix = "02_TRAINED" if trained else "01_UNTRAINED"
        description.model_checkpoint = CHECKPOINTS[description.model] if trained else None
        description.name = f"{prefix}__{RUN_TAG}__{description.name}"
        validate_run(description)
        save_yaml(description, OUTPUT_DIR)
        generated += 1

    print(f"Generated {generated} runs in {OUTPUT_DIR}")
    print(f"Run with: python run.py --schedule {OUTPUT_DIR} --strict-errors")


if __name__ == "__main__":
    main()