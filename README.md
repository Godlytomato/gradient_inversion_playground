# Gradient Inversion Playground

**Can an AI model reveal a private image from the information it shares while learning?**

Gradient Inversion Playground is a Python research toolkit for investigating that question. It recreates *gradient inversion attacks*—attempts to recover training data from model updates—and compares methods intended to reduce what those updates reveal.

This project combines machine-learning security research with an experiment runner, configurable attacks and defenses, saved results, and a visual results viewer.

> **The short version:** AI models learn by calculating updates called **gradients**. Those updates can contain clues about the data used to produce them. This project tests how much an attacker might recover from those clues, and what happens when the updates are changed before being observed.

## Why this matters

Imagine several organizations collaborating to train an AI model without directly sharing their private images. They may exchange model updates instead of the images themselves. That is useful—but **not automatically private**: some updates can be used to approximate the original training data.

Gradient inversion is one way to study this risk. The practical question is not just *“Can an attack run?”* but *“What information can it actually recover, under which assumptions, and how does a proposed defense change the result?”*

## How the project works

```mermaid
flowchart LR
    A["Training image"] --> B["Model computes gradients"]
    B --> C["Optional privacy transformation"]
    C --> D["Gradients observed by an attacker"]
    D --> E["Attempt to reconstruct the image"]
```

1. **Choose a setting.** Pick a dataset, neural-network model, reconstruction attack, and optional defense.
2. **Simulate what an attacker sees.** Compute gradients from an example image and, if selected, alter those gradients.
3. **Try to recover the image.** Optimize a candidate image so its gradients resemble the observed ones.
4. **Measure the result.** Compare the reconstructed image with the original using image-quality metrics; keep configuration, diagnostic, and error records.

The experiment runner separates the *attacker's available information* from *ground-truth information used to evaluate the attack*. This distinction matters when assessing whether an attack really succeeded.

## What I've built

| Part | What it does | Why it is useful |
| --- | --- | --- |
| **Reconstruction experiments** | Runs gradient inversion methods, including DLG and iDLG presets | Tests whether model updates expose example data |
| **Defense experiments** | Changes gradients using noise, clipping, pruning, quantization, and research-oriented transformations | Measures how different changes affect reconstruction |
| **Experiment framework** | Uses Python components and YAML configuration to combine models, datasets, attacks, and defenses | Makes comparisons reproducible and extensible |
| **Results and visualization** | Saves run metadata, image reconstructions, error reports, and metrics; provides a Streamlit viewer | Makes experiments inspectable rather than relying on a single screenshot |
| **Multi-server gradient-disguise experiment** | Splits a gradient into shares and studies what different subsets of those shares reveal | Explores a possible direction for reducing leakage when not every server is trusted |

### Two related research tracks

**1. Attack and defense benchmarking.** Run an attack against ordinary gradients, then compare it with the same attack applied to transformed gradients. The framework supports different models, attacks, metrics, and experimental settings. See the [technical guide](docs/TECHNICAL_GUIDE.md) for the protocol and implementation notes.

**2. Gradient disguise across multiple servers.** In a separate experimental workflow, multiple gradient shares are constructed to combine into the original update. The experiment tests whether a *subset* of those shares is closer to a chosen public example's gradient than to the private example's gradient—and then tests what reconstruction attacks actually produce. Gradient-space closeness **does not itself establish** that an attack will reconstruct the public example. See the [gradient-disguise experiment](experiments/coalition_disguise/README.md) and its [baseline failure review](experiments/coalition_disguise/REVIEW.md).

## What a result means

The viewer reports comparisons such as:

- **MSE (mean squared error):** the average squared difference between the reconstructed and original pixels. *Lower* generally means a closer pixel match.
- **SSIM (structural similarity):** a measure of visual similarity. *Higher* generally means the images have more similar structure.
- **Attack outcome and diagnostics:** whether an attack met the configured evaluation target, exhausted its budget, stalled, or encountered a numerical/setup error.

**An attack failing to reconstruct an image is not proof that a defense guarantees privacy.** The result depends on the model, dataset, attacker knowledge, optimization settings, and computational budget. The code also contains numerical and theoretical investigations; some proposed lower bounds remain conditional rather than certified guarantees.

## Try it yourself

The following commands are for a **CPU-based Python 3.12 environment**. They have not been independently clean-install tested as part of this documentation change. Execute them from the repository root.

```bash
git clone https://github.com/Godlytomato/gradient_inversion_playground.git
cd gradient_inversion_playground
python3 -m venv .venv
source .venv/bin/activate

# Install the CPU builds of PyTorch and torchvision
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
python -m pip install -r requirements-cpu.txt
python -m unittest discover -s tests -v
```

The tests use synthetic inputs and temporary databases; they do **not** require downloading CIFAR-10 or using a GPU.

### CLIP-confidence demo

`make_run.py` generates one single-image DLG / LeNet-5 / CIFAR-10 experiment with
no defense and one restart. DLG jointly optimizes unknown labels and pixels,
with full LBFGS updates (20 internal iterations) and no extra pixel clamp.
The demo starts from smooth random pixels, scales the squared gradient-matching
loss by a positive constant, and uses tighter optimizer tolerances to avoid
stalling on small gradients. Initialization uses no private images. It stops
as soon as the reconstructed image has the correct label with
CLIP confidence at least **0.90**, with a safety cap of 1,000 outer iterations.

```bash
source .venv/bin/activate
python -m pip install -r requirements-clip.txt
make run
```

`make run` generates the configuration in `demo_schedule/clip_confidence/` and
executes only that directory. To generate it without running, or adjust the budget:

```bash
python make_run.py
python make_run.py --iterations 2000 --threshold 0.90 --run
```

The first run downloads OpenAI CLIP's `ViT-B/32` weights to `checkpoint/clip/`
(from `openaipublic.azureedge.net`) and CIFAR-10 if needed. Restricted environments
need those download hosts enabled, or an existing local checkpoint passed with
`--clip-model /path/to/ViT-B-32.pt`. Results and the per-step `clip_confidence`
metric are saved to the existing SQLite database. A completed run stops with
`target_clip_confidence` when the target is reached, or `max_iterations` when its
budget is exhausted. Pixel convergence alone does not ensure a 0.90 CLIP score;
the classifier may also assign the original image a lower confidence.

For one image, `clip_confidence` is its top-1 CLIP softmax score when the predicted
label equals the original's ground-truth label; it is **zero for an incorrect
label**, even if that prediction is confident. For batches, images follow the
observer's configured matching rule; every label must be correct and the metric
is the **lowest** confidence in the batch. All dataset classes remain candidates,
including when sampling just one class. CIFAR-10 class names are in label-index
order. Other datasets can supply `data_def.class_names` or the metric's
`class_names` parameter, with one name per class.

The metric uses the checkpoint's learned logit scale and the prompt
`a photo of a {label}`. Its `temperature` parameter defaults to 1.0; set
`--temperature` only from a separately fitted calibration temperature if a
calibrated probability interpretation is needed. A raw score of 0.90 measures
CLIP confidence and semantic recovery, rather than guaranteeing 90% correctness
or recovery of the specific original image.

The demo selects the saved reconstruction by maximum `clip_confidence` and sets
`evaluation_target_clip_confidence: 0.90`, with `evaluation_target_mse: null`, so
MSE cannot override its final outcome. Labels are provided to the evaluator;
DLG optimizes its attack label alongside the reconstructed pixels. This is
evaluator-assisted stopping and image selection. For fixed-budget benchmarking, keep `attack_loss` selection,
omit the success policy, and use the CLIP evaluation target after the budget.
The general matrix generator in `validation/generator.py` retains its defaults.

### Run one example instead of the full experiment matrix

Create one experiment configuration, then run only that configuration:

```bash
python - <<'PY'
from pathlib import Path
from validation.generator import generate_run, save_yaml
from validation.registries.registry_builder import build_registries

presets = build_registries()
example = generate_run(
    presets["attacks"]["dlg"],
    presets["defenses"]["none"],
    presets["models"]["lenet5"],
    presets["datasets"]["cifar10"],
    target=0.02,
)
save_yaml(example, Path("demo_schedule"))
PY

python run.py --schedule demo_schedule --strict-errors
python -m streamlit run interface.py --browser.gatherUsageStats false
```

The first real CIFAR-10 run downloads the dataset into `data/`, needs internet access, and can be computationally expensive on CPU. The repository's existing `schedual/` directory contains many other configurations; **do not run that entire directory expecting a quick demo**. The unusual spelling `schedual` is the directory name used by the current code.

The runner initializes or migrates its SQLite database without deleting past experiments. **Do not use** `python -m database.setup --reset` unless you intentionally want to delete the existing database and results.

## Repository tour

| Location | Start here if you want to… |
| --- | --- |
| [`run.py`](run.py) | See how scheduled experiments are executed and errors are recorded |
| [`validation/`](validation/) | See experiment presets, generation, and configuration checks |
| [`reconstruction/`](reconstruction/) | Explore reconstruction attacks and optimization |
| [`transformations/`](transformations/) | Explore gradient defenses and transformations |
| [`observer/`](observer/) | See how attack behavior and reconstruction quality are measured |
| [`database/`](database/) and [`interface.py`](interface.py) | Explore saved results and the Streamlit viewer |
| [`experiments/coalition_disguise/`](experiments/coalition_disguise/) | Explore the multi-server gradient-disguise investigation |
| [`tests/`](tests/) | Review automated checks |
| [`docs/`](docs/) | Read numerical analyses, assumptions, limits, and deeper protocol details |

### A few terms in plain English

**Gradient:** numbers describing how a model should change its parameters as it learns from an example.

**Gradient inversion:** an attempt to work backward from those numbers to reconstruct the data that generated them.

**Defense / transformation:** a modification to the shared gradients intended to reduce information leakage.

**Gradient share:** one part of an update distributed across multiple participants; combining all shares recovers the intended update.

**Reproducible experiment:** a run with recorded configuration and random seeds so that comparisons can be repeated and audited.

## Research status and limitations

This is an **experimental research codebase**, not a deployed privacy service or a demonstrated security guarantee. The standard generated protocol currently evaluates randomly initialized models in evaluation mode; that is **not** the same as benchmarking production-trained models. The multi-server disguise study works with constructed shares and attack simulations, not a live network deployment.

For scientific assumptions, numerical convergence limits, and the difference between empirical evidence and certified claims, see the [technical guide](docs/TECHNICAL_GUIDE.md), [scientific-readiness analysis](docs/SCIENTIFIC_READINESS.md), and [residual-bound discussion](docs/RESIDUAL_BOUND.md).

## Denoising evaluation

From the repository root, run `make denoising-report` to score saved single-image CIFAR-10 runs in `database/playground.db`. Open `denoising_report/runner/scores.csv` for the four scores per complete pair and `denoising_report/runner/summary.csv` for counts and paired averages. To use another database or output directory, run `make denoising-report DENOISING_DB=path/to/runs.db DENOISING_OUTPUT=path/to/report`.

The [study guide](experiments/denoising/README.md) describes matching, exclusions, and the saved-image fallback. The pilot and validation manifests are historical plans.

For new YAML runs, append `- name: denoised_mse` to the existing `observer.metrics` list alongside `mse`.
The observer scores the same aligned batch after a channel-wise 3×3 opening followed by closing. Add `denoised_mse` to the logging metric list if you want its per-step history. Computing the optional metric copies images to CPU.
