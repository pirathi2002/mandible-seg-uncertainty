# Mandible segmentation from CT with uncertainty and conformal surface-error bounds

CT scan → mandible segmentation → watertight surface mesh (STL, in patient millimetres)
→ a per-vertex uncertainty map and a calibrated error bound in mm saying where the
geometry should not be trusted.

## Motivation

Patient-specific maxillofacial implants (mandibular reconstruction plates, total
temporomandibular joint replacements, cutting guides) are designed on a 3D bone
model taken from the patient's CT. Segmentation is the first step of that chain, and
its errors carry through to implant fit. Two things matter for that use and are
usually missing from segmentation papers:

1. **Error in millimetres on the surface**, not only Dice. A Dice of 0.95 can still
   hide a 3 mm error at the condyle or along the inferior border, which matters for
   plate contouring and screw placement.
2. **Knowing where the model is unsure.** A designer would like the mesh to flag
   regions that need manual review. A heuristic uncertainty map only helps if it
   tracks the actual error. A calibrated bound ("at 90 % of vertices the true
   surface lies within b(v) mm") is more useful than a raw score.

This repository is a small, reproducible study of both points on public head-and-neck
CT data. It is a research exercise, not a clinical tool.

## Dataset

**PDDCA v1.4.1**, Public Domain Database for Computational Anatomy
(<https://www.imagenglab.com/newsite/pddca/>, download without login, about 1.6 GB in three zip files).
It holds 48 head-and-neck CT scans from the RTOG 0522 trial (TCIA Head-Neck Cetuximab collection), with
manual contours of organs at risk, including the mandible. The protocol contours bone only, with teeth
excluded. 40 of the 48 scans include a mandible contour. In those scans the slice spacing is
1.25-3.0 mm and the in-plane spacing 0.76-1.27 mm.

- **Licence:** the maintainers distribute PDDCA as a public-domain database. The underlying CT images come
  from The Cancer Imaging Archive (TCIA), whose Head-Neck Cetuximab collection is released under
  **CC BY 3.0**. The example mesh in `results/` is derived from these data and is shared under the same
  terms with the attribution below. No CT images are redistributed in this repository.
- **Please cite:**
  - Raudaschl P. F. et al., "Evaluation of segmentation methods on head and neck CT: Auto-segmentation
    challenge 2015", *Medical Physics* 44(5):2020-2036, 2017. doi:10.1002/mp.12197
  - Bosch W. R. et al., "Data From Head-Neck_Cetuximab", The Cancer Imaging Archive, 2015.
    doi:10.7937/K9/TCIA.2015.7AKGJUPZ
  - Clark K. et al., "The Cancer Imaging Archive (TCIA): maintaining and operating a public information
    repository", *J. Digital Imaging* 26(6):1045-1057, 2013.

**Patient-wise split** (`results/split.json`). The test set is the 15 MICCAI 2015 challenge test scans
(0522c0555 to 0522c0878) that have a mandible contour. The other 25 scans are split at random (seed 0)
into 15 training, 2 validation and 8 calibration patients. No patient appears in more than one subset.

## Method

| Step | What is done |
|---|---|
| Pre-processing | Native voxel grid kept (no resampling, so metrics are on the original geometry). In-plane crop to the body. HU clipped to [-400, 1600] and scaled to [0, 1]. |
| Network | 2.5D U-Net: 5 adjacent axial slices in, mandible probability for the centre slice out. 4 resolution levels, instance norm, dropout p = 0.1 in the deep encoder and decoder blocks. |
| Training | Random 256 x 256 patches. 70 % are centred near the mandible and 30 % are drawn anywhere in the scan, so the model learns to reject maxilla, skull base and vertebrae. Dice + BCE loss, AdamW, cosine schedule, mixed precision on GPU. Augmentation: rotation ±12°, scale 0.85-1.15, left-right flip, HU scale and shift. Validation Dice picks the checkpoint. One model per seed (3 seeds). |
| Inference | Every axial slice of the whole scan. MC dropout with T = 8 samples per model. The **ensemble** averages the 3 seeds' MC means (24 samples). Post-processing keeps the largest connected component. |
| Uncertainty | Voxel-wise predictive entropy H[p̄] (total) and mutual information H[p̄] − E[H[p_t]] (epistemic). For the mesh, each map is smoothed with a 1.5 mm Gaussian and sampled at the vertices, so the value reflects how wide the uncertain band around the surface is. |
| Mesh | Marching cubes at p = 0.5 on the probability map (sub-voxel), using the true voxel spacing and origin. Vertices are in patient LPS millimetres. Largest component kept, then 10 Taubin smoothing iterations (approximately volume preserving). Exported as STL. A unit test checks volume and position in mm on an anisotropic grid. |
| Reference surface | The same marching cubes and smoothing applied to the manual mask. |
| Metrics (test) | Dice. HD95 and ASSD in mm from border voxels with anisotropic spacing (pooled symmetric distances, medpy convention). Per-vertex distance from the predicted mesh to the reference mesh (mean, 95th percentile). |
| Does uncertainty find the errors? | Per-patient Spearman ρ between vertex uncertainty and vertex error. AUROC of uncertainty for detecting vertices with error > 1 mm. Error by uncertainty decile. |
| Split-conformal step | Calibrated on the 8 calibration patients, evaluated on the 15 test patients. (a) **Bone envelope:** class-conditional voxel conformal with score 1 − p on reference-bone voxels, so the envelope {p ≥ t} should contain ≥ 95 % of bone voxels. (b) **Per-vertex error bound:** score d(v)/σ(v) with σ(v) = u(v) + β, where u is the vertex uncertainty and β is the median calibration u. The bound is b(v) = q·σ(v) mm with a 90 % target, compared against a constant-width band (σ = 1). |

**What the guarantee means here.** Split conformal assumes exchangeable data. Patients can reasonably be
treated as exchangeable, but voxels and vertices within one patient are correlated. The calibration
pools voxels and vertices across patients, so the stated coverage is a marginal, approximate target and
not a per-patient guarantee. That is why empirical coverage on the test patients is reported per
patient, along with its minimum. Coverage is conditioned on uncertainty terciles to check whether the
uncertainty-scaled band behaves better than a constant band where the model is unsure.

## Results

<!-- RESULTS -->

Full run on a Google Colab T4 GPU (85 min: 3 min data, 55 min training for 3 seeds, 27 min evaluation).
Test set: the 15 PDDCA test patients from the MICCAI 2015 challenge, never used for training or calibration.
Calibration: 8 separate patients. All numbers below come from `results/*.csv`.

### Segmentation and surface accuracy

| Model | Dice | HD95 (mm) | ASSD (mm) | Mesh mean error (mm) | Mesh 95th pct error (mm) |
|---|---|---|---|---|---|
| Single 2.5D U-Net, deterministic (mean ± SD over 3 seeds) | 0.948 ± 0.003 | 2.02 ± 0.23 | 0.36 ± 0.03 | – | – |
| Single U-Net, MC dropout (3 seeds) | 0.948 ± 0.003 | 1.98 ± 0.26 | 0.36 ± 0.04 | 0.39 ± 0.04 | 1.52 ± 0.35 |
| **Ensemble of 3 seeds + MC dropout** (mean ± SD over 15 patients) | **0.952 ± 0.013** | **1.60 ± 0.68** | **0.32 ± 0.12** | **0.35 ± 0.11** | **1.20 ± 0.56** |

The ensemble surface sits on average 0.35 mm from the reference, and 95 % of its vertices are within
1.2 mm. Across patients, Dice ranged from 0.934 to 0.974 and HD95 from 0.98 to 3.0 mm.

### Does the uncertainty find the bad regions?

Per-vertex uncertainty (smoothed predictive entropy) against actual surface error:

| Model | Spearman ρ | AUROC for detecting vertices with error > 1 mm |
|---|---|---|
| Single U-Net, MC dropout | 0.40 ± 0.02 | 0.78 ± 0.02 |
| **Ensemble** | **0.44 ± 0.11** | **0.87 ± 0.09** |

![Mesh uncertainty vs actual error](results/fig_mesh_uncertainty.png)

On the example test patient, the high-uncertainty regions (left) are the same places as the large
actual errors (right): the thin alveolar bone near the teeth and the condyles. A designer could use
this map to decide where to check or edit the model by hand.

![Uncertainty vs error](results/fig_uncertainty_vs_error.png)

### Calibrated error bounds in millimetres

Split-conformal bounds calibrated on the 8 calibration patients, evaluated on the 15 test patients
(ensemble):

| Bound | Target | Test coverage (mean) | Worst patient | Bound size |
|---|---|---|---|---|
| Voxel envelope around the predicted bone | 95 % | 92.7 % | 87.1 % | volume ratio 0.96 |
| Per-vertex surface error, **constant** band | 90 % | 91.9 % | 84.5 % | 0.77 mm everywhere |
| Per-vertex surface error, **uncertainty-scaled** band | 90 % | 92.1 % | 76.5 % | mean 0.80 mm, median 0.63 mm |

Coverage by uncertainty tercile (cut-offs from the calibration set):

| Vertex uncertainty | Mean actual error | Constant band coverage | Scaled band coverage | Scaled band size |
|---|---|---|---|---|
| low | 0.21 mm | 97.6 % | 88.7 % | 0.48 mm |
| mid | 0.26 mm | 97.2 % | 93.4 % | 0.62 mm |
| high | 0.57 mm | **81.6 %** | **92.6 %** | 1.23 mm |

![Conditional coverage](results/fig_conditional_coverage.png)

- **The constant band hides a problem**: it reaches 90 % on average only by over-covering the easy
  regions (97-98 %), while it covers just 81.6 % of the high-uncertainty vertices, exactly where the
  errors are.
- **The uncertainty-scaled band spreads coverage much more evenly** (88.7-93.4 % across terciles). It
  is tight (0.48 mm) where the model is confident and wide (1.23 mm) where it is not, with almost the
  same average width.
- **Honest caveat**: the voxel envelope fell short of its 95 % target (92.7 %), and per-patient coverage
  varies. Conformal guarantees are marginal and assume exchangeable samples, but voxels and vertices
  within one patient are strongly correlated, and only 8 patients were used for calibration. A
  patient-level calibration with more patients would be the next step.

![Example slices](results/fig_example_slices.png)

`results/example_0522c0555_ensemble_mesh.stl` is the predicted mesh for one test patient in patient
millimetres (derived from TCIA data, CC BY 3.0, see Dataset).

## Reproduce

**Full run (Google Colab, T4 GPU):** open `colab/run_colab.ipynb` in Colab, select a T4 runtime and run
all cells. The single command it runs is:

```bash
pip install -r requirements.txt
python run_pipeline.py --profile colab --data-dir /content/data --runs /content/runs --results results
```

Stages: download and verify PDDCA, cache arrays, split, train 3 seeds, run MC-dropout and ensemble
inference on the calibration and test patients, calibrate conformal bounds, compute test metrics, then
write meshes, figures and CSVs. Later stages can be re-run alone, for example `--stages eval report`.
Measured on a Colab T4: 3.2 min data, 54.7 min training (3 seeds), 26.8 min evaluation, about 85 min end to end.

**Smoke test (CPU, about 30 s, no download):** this runs the identical pipeline on synthetic phantoms (a
horseshoe "mandible" plus an unlabelled vertebra-like distractor). It checks the plumbing only, and its
numbers mean nothing.

```bash
python run_pipeline.py --profile smoke      # writes results_smoke/ (git-ignored)
python -m pytest -q                         # unit tests + the same smoke run
```

Unit tests cover: mesh coordinates and volume in mm on an anisotropic grid, watertightness, surface
distances in mm, finite-sample split-conformal coverage on synthetic data (marginal, normalised
heteroscedastic, voxel-envelope), and an end-to-end phantom run.

## Repository layout

```
run_pipeline.py          one command: data -> train -> eval -> report
colab/run_colab.ipynb    Colab notebook (clone, install, run, download results.zip)
src/mandseg/
  config.py              run profiles (colab, laptop, smoke)
  prepare.py             PDDCA download, checks, caching, patient-wise split
  data.py                NRRD loading (z, y, x) + spacing/origin handling
  phantom.py             synthetic phantoms for the smoke test
  model.py               2.5D U-Net with MC dropout
  train.py               patch sampler, augmentation, training loop
  infer.py               slice-wise volume inference, MC dropout, entropy
  mesh.py                marching cubes in mm, Taubin smoothing, vertex sampling
  metrics.py             Dice, HD95, ASSD (mm), AUROC
  conformal.py           split-conformal quantile, envelope, vertex bounds
  evaluation.py          inference + metrics + conformal on cal/test
  report.py              summary CSVs and figures
tests/                   pytest unit tests
results/                 CSV tables, figures, example STL (after a run)
```

## Limitations

- Small data: 15 training patients from a single trial cohort, one CT protocol family, and an
  oncology population (not trauma or tumour-resected mandibles, which matter most for implants).
- The reference contours are radiotherapy-style organ-at-risk delineations. They are not
  implant-planning segmentations: slice thickness is up to 3 mm and teeth are excluded. Errors in mm are
  measured against these contours, not against a physical ground truth.
- Mesh smoothing is applied to both prediction and reference, and the reported surface errors depend on
  that choice.
- The conformal coverage is marginal and approximate (see above). It does not guarantee the error at a
  particular vertex of a particular patient.
- Not clinically validated, and not intended for clinical use.

## Licence

Code: MIT (see `LICENSE`). Data and derived meshes: see the dataset section.
