
from dataclasses import asdict
from itertools import product
from pathlib import Path
import inspect

import yaml

from run_utils.svd_settings import DENSE_DEFAULTS
from run_def import (
    run_desc,
    function_package,
    observer_description,
    logging_description,
    best_selection_description,
)

from validation.registries.registry_builder import build_registries

from validation.validator import (
    resolve_selection,
    validate_compatibility,
    validate_run,
)


# ---------------------------------------------------------
# Construct one run description
# ---------------------------------------------------------

def generate_run(
    attack_preset,
    defense_preset,
    model_preset,
    dataset_preset,
    target,
    *,
    success_policies=None,
    fail_policies=None,
    metrics=None,
    best_selection=None,
    evaluation_target_mse="default",
    evaluation_target_clip_confidence=None,
) -> run_desc:

    attack = attack_preset.build()

    # Pass target to defenses that require target_error.
    defense_parameters = {}
    builder_parameters = inspect.signature(defense_preset.builder).parameters
    if "target_error" in builder_parameters:
        defense_parameters["target_error"] = target

    model = model_preset.build()
    data = dataset_preset.build()
    if model == "lenet5" and defense_preset.name in {"min_svd_lower_bound", "min_svd_noise_reference"}:
        # Single-image CIFAR fits 768 steps within the existing basis memory cap.
        defense_parameters["krylov_max_iterations"] = 768
    if model == "lenet5" and data.dataset == "cifar10" and data.size == 1:
        if "dense_max_elements" in builder_parameters and "dense_max_input_size" in builder_parameters:
            # The bounded dense solver can resolve modes that matrix-free
            # iteration misses on a single CIFAR-10 image with LeNet-5.
            defense_parameters.update(DENSE_DEFAULTS)
    if model.startswith("resnet") and "softplus_beta" in builder_parameters:
        defense_parameters["softplus_beta"] = 10.0
    defense = defense_preset.build(**defense_parameters)

    name = (
        f"{attack_preset.name}"
        f"__{defense_preset.name}"
        f"__{model_preset.name}"
        f"__{dataset_preset.name}"
    )

    # Default observer policies
    if success_policies is None:
        success_policies = []

    if fail_policies is None:
        fail_policies = [
            function_package(
                name="max_iterations",
                parameters={
                    "limit": attack_preset.max_iterations,
                },
            ),
        ]

    if metrics is None:
        metrics = [
            function_package(name="mse"),
            function_package(name="psnr"),
            function_package(name="ssim"),
        ]

    if best_selection is None:
        best_selection = best_selection_description(
            metric="attack_loss",
            direction="minimize",
        )

    if evaluation_target_mse == "default":
        evaluation_target_mse = target

    # Automatically log configured metrics plus attack loss.
    logging_metrics = list(dict.fromkeys(
        [metric.name for metric in metrics] + ["attack_loss"]
    ))

    return run_desc(
        name=name,
        model=model,
        data=data,
        gradient_transformations=defense,
        attack=attack,

        attack_name=attack_preset.name,
        defense_name=defense_preset.name,

        observer=observer_description(
            success_policies=success_policies,
            fail_policies=fail_policies,
            metrics=metrics,

            logging=logging_description(
                logging_type="database",
                metrics=logging_metrics,
            ),

            best_selection=best_selection,

            oracle_selection=best_selection_description(
                metric="mse",
                direction="minimize",
            ),

            batch_matching="assignment",

            evaluation_target_mse=evaluation_target_mse,
            evaluation_target_clip_confidence=(
                evaluation_target_clip_confidence
            ),
        ),
    )


# ---------------------------------------------------------
# Save run description to YAML
# ---------------------------------------------------------

def save_yaml(
    description: run_desc,
    output_directory: Path,
) -> Path:

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    path = output_directory / f"{description.name}.yaml"

    with path.open("w") as file:
        yaml.safe_dump(
            asdict(description),
            file,
            sort_keys=False,
        )

    return path


# ---------------------------------------------------------
# Generate complete validation matrix
# ---------------------------------------------------------

def generate_yamls(
    attacks: list[str] | None = None,
    defenses: list[str] | None = None,
    models: list[str] | None = None,
    datasets: list[str] | None = None,
    target: float | None = 0.02,
) -> list[Path]:

    if target is None:
        target = 0.02

    if not 0 <= target < float("inf"):
        raise ValueError(
            "Target MSE must be finite and nonnegative"
        )

    # Build current registries automatically.
    registries = build_registries()

    selected_attacks = resolve_selection(
        attacks, registries["attacks"]
    )

    selected_defenses = resolve_selection(
        defenses, registries["defenses"]
    )

    selected_models = resolve_selection(
        models, registries["models"]
    )

    selected_datasets = resolve_selection(
        datasets, registries["datasets"]
    )

    descriptions = []

    # Construct all combinations.
    for attack, defense, model, dataset in product(
        selected_attacks.values(),
        selected_defenses.values(),
        selected_models.values(),
        selected_datasets.values(),
    ):

        validate_compatibility(
            attack, defense, model, dataset
        )

        description = generate_run(
            attack,
            defense,
            model,
            dataset,
            target,
        )

        validate_run(description)

        descriptions.append(description)

    # Validate the complete matrix before writing files.
    names = [
        description.name
        for description in descriptions
    ]

    if len(names) != len(set(names)):
        raise ValueError(
            "Generated runs contain duplicate names"
        )

    output_directory = Path("schedual")

    paths = []

    for description in descriptions:
        path = save_yaml(
            description,
            output_directory,
        )
        paths.append(path)

    print(f"Generated {len(paths)} YAML files")

    return paths
