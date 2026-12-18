# ANA recognition — selected pooled MLP

**One model, no experiment folders.** This repository contains the primary classifier with the highest measured final test mAP in Mamoona Nisar's frozen-feature ANA study.

| Final test metric | Three-seed result |
|---|---:|
| mAP, mean ± seed SD | **0.6844 ± 0.0024** |
| Rare-label mAP, seed mean | **0.4386** |
| Macro-F1, seed mean | **0.6035** |

These are the completed study's results on 978 eligible test records, not measurements from running this compact release. All three seeds are reported; there is no best-seed selection or ensemble. The test cohort was historically exposed and patient grouping remains unverified. Numerical superiority over the study's MIL comparator was not established by paired uncertainty.

## Model

Input: **257 × 1,024** frozen visual tokens per record. L2-normalize each token, concatenate CLS with the mean of the 256 patch tokens, and standardize the pooled coordinates using training-only statistics. A 256-unit ReLU layer, dropout 0.3 and eight sigmoid outputs predict potentially coexisting ANA pattern labels.

Selected settings: BCE, AdamW learning rate 0.0001, weight decay 0.01, batch size 32, gradient clipping at norm one, **22 final-refit epochs** and frozen decision threshold **0.30**. There are 526,600 trainable parameters. Named seeds 42–44 use effective refit seeds 59–61.

## Install and check

Python 3.12 is the tested version:

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_ana_mlp
```

For CPU-only installation, install torch 2.6.0 from its official CPU wheel index before installing requirements.txt.

## Use with authorized data

No feature arrays or trained checkpoints are included. A newly instantiated model is untrained and does not reproduce the reported accuracy. With an authorized checkpoint and an NPY array of shape `[N,257,1024]`:

```bash
python ana_mlp.py --checkpoint weights.pt --features tokens.npy --out predictions.npz
```

For a fixed final refit, `ana_mlp.fit(training_tokens, training_labels, named_seed=42)` returns the model and 22-epoch history. Supply **only the previously audited, eligible training partition**, with binary labels of shape `[N,8]`; test data must not enter training or scaler fitting. The compact API does not recreate the full study's audit, cross-validation or selection procedure. Save its state with `torch.save(model.state_dict(), "weights.pt")` to a new private file.

The stored features are researcher-restricted and are not redistributed or covered by the code license. Extraction/projection provenance remains unresolved; this is not zero-shot image–text classification or clinical validation. The original manuscript and broader comparison code remain in the author's course archive.

## Files

`ana_mlp.py` contains the selected model, training-only scaler, fixed refit and checkpoint-compatible prediction. `results.json` records the historical settings and all three seed results. `test_ana_mlp.py` checks the compact implementation. The remaining files provide dependencies, citation metadata, the MIT license and private-file exclusions.

Author: **Mamoona Nisar**. MIT licensed; third-party software and the restricted source dataset retain their own terms. AI-assisted implementation and drafting were used in the study.
