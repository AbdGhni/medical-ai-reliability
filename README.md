# How much should you trust a medical image classifier? Calibration and conformal prediction on MedMNIST

A classifier that says "pneumonia, 97%" should be right about 97% of the time when it says that. And a system that promises "the true diagnosis is in this set 90% of the time" should keep that promise for every diagnosis, not only on average. This project trains two medical image classifiers and checks both promises on held-out data: calibration (temperature scaling) and conformal prediction sets (split conformal, class-conditional conformal).

Research project on public datasets. Not a medical device.

![Per-class coverage, DermaMNIST](results/dermamnist_coverage_per_class.png)

## Data and protocol

Two MedMNIST v2 datasets at 64 x 64 pixels (Yang et al., 2023), with their official splits:

| Dataset | Task | Train | Validation | Test | Licence |
|---|---|---|---|---|---|
| PneumoniaMNIST | Chest X-ray, normal vs pneumonia | 4,708 | 524 | 624 | CC BY 4.0 |
| DermaMNIST | Dermatoscopy (HAM10000), 7 classes | 7,007 | 1,003 | 2,005 | CC BY-NC 4.0 |

- Model: ResNet-18 pretrained on ImageNet, fine-tuned for 15 epochs (AdamW, cosine schedule, light augmentation), seed 42, trained on a 2-core CPU (the script uses a GPU when one is available).
- The validation split is cut in two halves (seeded): the first picks the epoch with the lowest validation loss; the second, never used for training or model selection, fits the temperature and calibrates the conformal sets.
- Every number below is on the official test split.

## Results

### Accuracy and calibration (test split)

| | PneumoniaMNIST | DermaMNIST |
|---|---|---|
| Accuracy | 89.3% | 82.0% |
| Balanced accuracy | 85.9% | 63.7% |
| AUROC (macro, one-vs-rest for Derma) | 0.981 | 0.952 |
| ECE before / after temperature scaling | 0.084 / 0.072 (95% CI 0.053-0.098) | 0.037 / 0.024 (95% CI 0.019-0.042) |
| NLL before / after | 0.570 / 0.360 | 0.540 / 0.528 |
| Temperature T | 1.81 | 1.29 |

ECE: expected calibration error with 15 bins; intervals from 1,000 bootstrap resamples of the test images. On PneumoniaMNIST, 65 of 234 normal X-rays are classified as pneumonia, while the model reaches 96.9% accuracy on the calibration half of the validation split. On DermaMNIST, balanced accuracy is low because the minority classes are confused with melanocytic nevi, which make up 67% of the test split.

![Reliability, PneumoniaMNIST](results/pneumoniamnist_reliability.png)

### Conformal prediction sets, target 90% coverage

Split conformal prediction turns probabilities into a set of labels with a guarantee: if calibration and test images are exchangeable, the set contains the true label at least 90% of the time **on average over all images**. Three variants, all calibrated on the calibration half of the validation split (262 and 502 images):

- **LAC** (Sadinle et al., 2019): keep every label whose probability is above one threshold.
- **APS** (Romano et al., 2020): randomized, adapts the set size to the image's uncertainty; mean over 50 random seeds.
- **Mondrian** (class-conditional): one threshold per true class, so that coverage holds class by class. When a class has fewer than 9 calibration images, no valid threshold exists at 90% and the class is always kept.

| | PneumoniaMNIST | DermaMNIST |
|---|---|---|
| Coverage / mean set size, LAC | **76.4%** / 0.82 | 90.1% / 1.38 |
| Coverage / mean set size, APS (50 seeds; coverage range) | 85.2% / 1.02 (79.3-88.9) | 91.3% / 1.73 (88.9-93.3) |
| Coverage / mean set size, Mondrian | 77.9% / 0.82 | 91.3% / **3.68** |
| Coverage / mean set size, LAC calibrated on half of the test split (mean of 200 random halves) | 90.0% (sd 2.6) / 1.03 | 90.1% (sd 1.2) / 1.38 |

Files: `results/*_analysis.json` (all conformal numbers), `results/*_metrics.json` (training, calibration, LAC).

## What the results show

**1. PneumoniaMNIST: the guarantee breaks when calibration data does not come from the deployment setting.** LAC coverage is 76.4%, far below the promised 90%, and only 41.0% for normal X-rays (18% of test images get an empty set). The validation images come from the same pool as the training images (the original Kermany et al. dataset; MedMNIST does not group them by patient, so validation may share patients with training), while the test images are a separate collection: accuracy is 96.9% on the calibration half against 89.3% on test. The class mix also differs (normal: 23% of calibration images, 37.5% of test images), but label shift is not the whole story: class-conditional calibration still covers only 50% of normal X-rays. Calibrating on half of the test split restores 90.0% on average, but normal X-rays stay at 73.9%: local calibration fixes marginal coverage, not coverage for each class. The guarantee is only as good as the exchangeability assumption; weighted conformal prediction under covariate shift (Tibshirani et al., 2019) is the natural next step.

**2. DermaMNIST: 90% on average, not 90% for each diagnosis.** LAC coverage is 90.1%, as promised. Per class it is not: melanocytic nevi (1,341 test images) are covered 95.5% of the time, but **melanoma only 78.9%** (95% CI 73-84%), actinic keratoses 65.2% and dermatofibroma 43.5% (10 of 23 test images, CI 23-66%). The common, benign class carries the average. Two ways to protect the rare classes:
- APS keeps more labels when the model is unsure: melanoma 86.7% for a mean set of 1.73 labels.
- Mondrian brings every class to 86% or more (melanoma 96.4%), but the mean set grows to 3.68 of 7 labels, partly because dermatofibroma and vascular lesions have only 7 calibration images each and are therefore always included.

In any screening setting a missed melanoma costs more than a larger set, so this trade-off has to be chosen, not left to the default. At 64 x 64 pixels and with possible lesion overlap between splits, these numbers do not support any clinical use.

**3. Temperature scaling helps a little, and cannot fix a shift.** ECE goes from 0.084 to 0.072 on PneumoniaMNIST; the uncalibrated value lies inside the bootstrap interval of the calibrated one (0.053-0.098), so that gain is not significant. On DermaMNIST it goes from 0.037 to 0.024 (95% CI of the calibrated value 0.019-0.042). On PneumoniaMNIST, the remaining miscalibration comes from the validation/test gap, which a temperature fitted on validation cannot see.

## Demo

`demo/app.py` (Gradio): choose a dataset and a test image (or upload one), and see the raw probabilities, the temperature-scaled probabilities and the 90% LAC prediction set. The weights are in `models/` (fp16, 22 MB per model, split into parts under 9 MB that the demo joins back). Any guarantee only holds for images from the same distribution as the test split: an uploaded photo gets a set, but no coverage promise.

![Demo](results/demo.png)

## Run it

```bash
pip install -r requirements.txt
python src/train_eval.py --dataset pneumoniamnist --epochs 15   # about 11 min on a 2-core CPU
python src/train_eval.py --dataset dermamnist --epochs 15       # about 23 min on a 2-core CPU
python src/analysis.py --dataset pneumoniamnist
python src/analysis.py --dataset dermamnist
python src/export.py --dataset pneumoniamnist                   # fp16 weights + demo images
python demo/app.py                                              # http://localhost:7864
pytest -q tests
```

Colab: `notebooks/reliability_colab.ipynb` (uses the GPU if the runtime has one).

## Limitations

- 64 x 64 images, one architecture, one seed, one training run per dataset: the accuracy figures are not competitive with the MedMNIST leaderboard and are not the point of the project.
- The Mondrian results on small classes rest on few calibration images (7 dermatofibromas and 7 vascular lesions in the calibration half: too few for any 90% threshold). Per-class coverages on small test classes have wide intervals.
- The "calibrated on test half" result shows what local calibration can do; it is not a deployable protocol, since it needs labels from the target site.
- DermaMNIST comes from HAM10000, with several images per lesion; the MedMNIST splits are not grouped by lesion, so test images may share lesions with training images.
- ECE with 15 bins is a biased estimate, unstable with few images per bin (PneumoniaMNIST bins hold 2 to 546 images).

## Licences

Code: MIT (`LICENSE`). PneumoniaMNIST is CC BY 4.0. DermaMNIST (from HAM10000) is **CC BY-NC 4.0**: the DermaMNIST example images in `demo/examples/dermamnist/` and the weights trained on it (`models/dermamnist_resnet18_fp16.pt`) are for non-commercial use only.

## Sources

- Yang J. et al., 2023. MedMNIST v2: a large-scale lightweight benchmark for 2D and 3D biomedical image classification. Scientific Data. https://medmnist.com
- Guo C. et al., 2017. On calibration of modern neural networks. ICML.
- Angelopoulos A., Bates S., 2021. A gentle introduction to conformal prediction and distribution-free uncertainty quantification. arXiv 2107.07511.
- Sadinle M., Lei J., Wasserman L., 2019. Least ambiguous set-valued classifiers with bounded error levels. JASA.
- Romano Y., Sesia M., Candès E., 2020. Classification with valid and adaptive coverage. NeurIPS.
- Tschandl P. et al., 2018. The HAM10000 dataset. Scientific Data.
- Kermany D. et al., 2018. Identifying medical diagnoses and treatable diseases by image-based deep learning. Cell.
- Tibshirani R. et al., 2019. Conformal prediction under covariate shift. NeurIPS.

## Author

Abdullah Ghani, Data & AI engineering student at ECE Paris, apprentice Data & AI engineer at Danone Research.
