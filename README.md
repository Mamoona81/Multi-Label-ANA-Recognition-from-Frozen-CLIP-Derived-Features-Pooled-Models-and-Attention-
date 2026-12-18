# Multi-Label ANA Recognition from Frozen CLIP-Derived Features

A compact supervised classifier for **eight potentially coexisting HEp-2 fluorescence pattern labels**, using researcher-provided visual features.

**Research question:** How well can a small classifier recognize ANA patterns when only frozen visual representations are available?

The selected pooled MLP achieved **0.6844 ± 0.0024 test mAP across three seeds**, with **526,600 trainable parameters**. This repository packages that model from the completed study: its implementation, fixed training settings, historical results, and synthetic checks.

## The problem and motivation

Antinuclear antibody (ANA) testing involves interpreting fluorescence patterns in HEp-2 cell microscopy. Several patterns can occur together, making recognition a **multi-label task**: a record may belong to more than one category. Manual interpretation requires expertise, and rare patterns provide fewer examples for learning. The dataset researchers discuss these challenges in [Self-Paced Learning for Images of Antinuclear Antibodies](https://arxiv.org/abs/2511.21519).

The original microscopy images could not be shared under the provider's institutional restrictions. Researchers instead supplied stored features described as CLIP-derived tokens. [CLIP](https://proceedings.mlr.press/v139/radford21a.html) learns visual representations from image–text supervision; here, the supplied representations are fixed and a supervised classification head learns the ANA labels. The code takes features as input rather than extracting them from images.

The contribution of this compact release is a transparent pooled baseline and an explicit account of its strengths and remaining rare-pattern errors. It is a research implementation for pattern recognition, not a disease-diagnosis system or a reproduction of the provider's self-paced learning method.

## Data and label imbalance

The feature audit found **6,563 records**. Four records involved in exact-feature duplicates with conflicting labels were excluded, leaving **6,559 eligible records**: **5,581 development** and **978 test**. The broader study used five development folds for model selection; the final models were refitted on the eligible development cohort. This compact release implements the selected refit and inference, rather than that full selection workflow.

Each record contains **257 × 1,024** stored values: one global CLS token and 256 patch tokens. This is the audited array shape; the exact extraction/projection provenance remains unresolved, so these arrays should not be assumed to be text-aligned CLIP embeddings.

The table gives the exact output-column order. Compound names preserve the supplied label groups.

| Column | Pattern label | Development positives | Test positives |
|---:|---|---:|---:|
| 0 | Golgi | 96 | 20 |
| 1 | Homogeneous | 1,445 | 325 |
| 2 | Nucleolar | 590 | 91 |
| 3 | Nuclear dot | 241 | 38 |
| 4 | Centromere | 527 | 86 |
| 5 | Nuclear membrane / peripheral | 326 | 47 |
| 6 | Cytoplasm / mitochondria | 2,215 | 329 |
| 7 | Speckled / granular / DFS70 | 3,488 | 625 |

Counts exceed the number of records when summed because labels can coexist. The most frequent development label has about **36 times** as many positives as Golgi. The cohort contains pattern-labeled records; it does not establish ANA-positive versus ANA-negative screening performance.

## How the code works

```mermaid
flowchart LR
    A["Stored tokens<br/>257 x 1024"] --> B["Per-token L2<br/>normalization"]
    B --> C["CLS + mean patches<br/>2048 coordinates"]
    C --> D["Training-fitted<br/>standardization"]
    D --> E["MLP head<br/>2048 → 256 → 8"]
    E --> F["Sigmoid scores<br/>threshold 0.30"]
```

1. **Normalize and pool.** L2-normalize each token, keep the CLS token, and average the 256 normalized patch tokens. Concatenating the two summaries produces 2,048 coordinates containing global and averaged patch evidence.
2. **Standardize from training data.** Fit each pooled coordinate's center and scale using the training partition only. Save these statistics with the model and reuse them during inference.
3. **Learn eight scores.** A 256-unit hidden layer with ReLU and dropout feeds eight logits. Training uses binary cross-entropy with logits; inference applies a sigmoid to each output. Scores need not sum to one.
4. **Make multi-label decisions.** Predict each label whose score is at least **0.30**, the threshold frozen from development selection. Multiple labels can be predicted for the same record.

The selected final refit uses **22 epochs**, AdamW with learning rate **0.0001** and weight decay **0.01**, dropout **0.3**, batch size **32**, and gradient clipping at norm **1.0**. Named study seeds 42–44 use effective refit seeds 59–61. These settings are fixed in the compact training function; there is no encoder fine-tuning or text prompting.

## Results and what they mean

These are **historical results from the completed study** on 978 eligible test records, not a rerun of this release. Values are the mean ± **sample standard deviation across all three seeds**; no best seed or ensemble is selected.

| Metric | Mean ± seed SD | Interpretation |
|---|---:|---|
| **mAP** | **0.6844 ± 0.0024** | Average ranking quality, giving each of the eight labels equal weight |
| Rare-label mAP | 0.4386 ± 0.0017 | Average AP for the fixed Golgi, nuclear-dot, and membrane/peripheral group |
| Macro-F1 | 0.6035 ± 0.0071 | Mean label-wise precision–recall balance at threshold 0.30 |
| Micro-F1 | 0.7896 ± 0.0018 | Precision–recall balance after pooling all record–label decisions |

![Horizontal chart of mean test average precision across three seeds for eight ANA labels. Cytoplasm/mitochondria leads at 0.923; nuclear dots are lowest at 0.223. Error bars show seed SD and each row includes its test-positive count.](results.svg)

*Error bars show ± one sample SD across three training seeds. Positive counts refer to records in the same 978-record test cohort. Small seed variation does not measure uncertainty from sampling new patients. The exact class results and seed values are in [results.json](results.json).*

**The main finding:** the selected pooled classifier ranks some patterns much better than others. Cytoplasm/mitochondria and speckled/granular/DFS70 reach mean AP of **0.923** and **0.915**, while nuclear dots remain difficult at **0.223**. Golgi reaches **0.522 AP**, but has only **20 test positives**. The overall score therefore conceals substantial variation in rare-pattern performance.

**Reading the metrics:** average precision (AP) summarizes precision–recall ranking for one label; mAP averages those AP values. **0.6844 mAP does not mean 68.44% accuracy.** Macro-F1 weights labels equally, while micro-F1 is more influenced by frequent labels. AP uses scores across decision cutoffs; the F1 values use the frozen 0.30 cutoff. A sigmoid score is not a clinically validated probability.

The pooled MLP was selected on development evidence and had the highest measured final test mAP among the primary study pipelines. Paired uncertainty did **not** establish superiority or equivalence relative to the attention-MIL comparator. This release retains the selected MLP implementation only.

## Install and check

Python **3.12** is the tested version. From the repository root:

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_ana_mlp
```

The **seven synthetic tests** check architecture, pooling order, training-only scaling, checkpoint loading, multi-label decisions, deterministic fixed refitting, and invalid-input rejection. They can run without the restricted ANA dataset and do not reproduce the historical performance numbers.

For a CPU-only environment, install the pinned Torch build first:

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## Use with authorized features and weights

**Feature arrays and trained checkpoints are not bundled.** A newly instantiated model is untrained. The following examples require your own authorized, compatible files.

### Predict with a checkpoint

```bash
python ana_mlp.py --checkpoint weights.pt --features tokens.npy --out predictions.npz
```

`tokens.npy` must contain a nonempty numeric array of shape **`[N, 257, 1024]`** with finite, nonzero tokens. Add `--device cuda` for a compatible GPU; CPU is the default. Choose a new output filename: the command refuses to overwrite an existing file.

The output NPZ contains:

| Key | Shape | Meaning |
|---|---|---|
| `scores` | `[N, 8]` | Sigmoid scores in the label order above |
| `predictions` | `[N, 8]` | Boolean decisions at threshold 0.30 |
| `class_names` | `[8]` | Machine-readable names matching the output columns |

### Fit the selected classifier

```python
from pathlib import Path
import numpy as np
import torch
from ana_mlp import fit

# Supply only an audited, eligible training partition.
tokens = np.load("training_tokens.npy", mmap_mode="r", allow_pickle=False)
labels = np.load("training_labels.npy", allow_pickle=False)  # binary [N, 8]
checkpoint = Path("my_refit_weights.pt")
if checkpoint.exists():
    raise FileExistsError("Choose a new checkpoint filename")

model, history = fit(tokens, labels, named_seed=42, device="cpu")
torch.save(model.state_dict(), checkpoint)
```

`fit` returns the trained model and a 22-epoch training-loss history. The caller must establish cohort eligibility, label order, and training/evaluation separation before calling it. Test records must not enter training or scaler fitting. The function does not perform the original feature audit, cross-validation, model selection, or test scoring.

## Limits and data access

- **Evaluation:** the test cohort was historically exposed during earlier coursework, and patient/specimen grouping remains unverified. These results are not untouched external or patient-independent validation.
- **Rare patterns:** small positive counts and label co-occurrence limit interpretation. Three-seed SD describes training variability, not a patient-level confidence interval.
- **Feature provenance:** the audited tokens have 1,024 coordinates; exact extraction/projection details remain unresolved. Text alignment and zero-shot classification are not established.
- **Data rights:** the hospital-owned source images and researcher-restricted features are not redistributed. This code's MIT license grants no access or redistribution rights to those data or trained weights.
- **Research use:** the project does not establish clinical validity, disease diagnosis, biological localization, or an ANA-positive/negative screening tool.

## Repository contents and attribution

The repository stays flat: `ana_mlp.py` contains the selected classifier, scaler, fixed refit, and inference; `test_ana_mlp.py` contains the synthetic checks; [results.json](results.json) contains historical metrics and aggregate graph data; [results.svg](results.svg) visualizes those data. The remaining files provide this README, dependencies, private-file exclusions, the MIT license, and citation metadata. Broader comparisons and the manuscript remain in the author's course archive.

**Author: Mamoona Nisar.** Cite the software using [CITATION.cff](CITATION.cff). Thanks to the ANA dataset researchers for supplying extracted features for academic use. AI-assisted implementation and drafting were used in the study.

Project code and authored documentation are [MIT licensed](LICENSE); third-party software and the restricted source dataset retain their own terms.
