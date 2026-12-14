# Computer Vision for Cancer Imaging

Course research prototype for **BSCS 4388 Computer Vision** (Final Project, Medical Image Analysis).
Two supervised tasks on public medical-imaging datasets:

| Task | Output | Data | Model |
|---|---|---|---|
| **1. Lung tumor detection and segmentation** (CT) | pixel mask, connected regions, bounding boxes | Medical Segmentation Decathlon, Task 06 Lung (63 scans) | small 2-D U-Net (TensorFlow/Keras) |
| **2. Skin lesion classification** (dermoscopy) | melanoma vs benign score | SIIM-ISIC 2020, 256x256 JPEG version on Kaggle (33,126 images) | frozen ImageNet MobileNetV3Small + new head |

**Authors:** Manour Alsulaiman , Norah Abumelha
**Instructor:** Dr. Anas Al-Tirawi

> This is a course prototype. It is **not** a diagnostic tool and must not be used for medical decisions.

## Repository contents

| File | Purpose |
|---|---|
| `01_Lung_Tumor_CT.ipynb` | Lung CT pipeline: download, scan-level split, preprocessing, U-Net, tumor-weighted retraining, threshold selection, bounding boxes, export |
| `02_Skin_Lesion_Classification.ipynb` | Melanoma pipeline: download, patient-level split, transfer learning, F2 cutoff, evaluation, export |
| `03_Live_Demo.ipynb` | Loads the saved models and runs one held-out example per task in seconds (no dataset download) |
| `demo_artifacts/` | Trained models, settings, small sample inputs and result figures used by the demo |
| `DATASETS.txt` | Dataset sources |
| `requirements.txt` | Python packages (Google Colab already has most of them) |

## How to run
1. Open the notebooks in Google Colab with a GPU runtime (Runtime > Change runtime type).
2. Run `01_Lung_Tumor_CT.ipynb` and `02_Skin_Lesion_Classification.ipynb` from top to bottom. The lung dataset is about 8.5 GB, so the first download is slow.
3. The last cell of each notebook exports the trained model and a few demo samples to a zip.
4. To only see the models in action, run `03_Live_Demo.ipynb` (point it at this repository or upload the zips).

## Methods in brief
**Lung (CT).** Scans are split 45 / 9 / 9 *by scan* before any slice is sampled, which prevents slices of one patient leaking across splits. Up to 4 tumor and 4 tumor-free slices are sampled per scan (360 / 72 / 72 slices), CT is clipped to -1000..400 HU, scaled to [0, 1] and resized to 256 x 256. A first baseline predicted only background (test Dice 0.000), so the model was retrained with 25x tumor-pixel weighting in the BCE term plus a Dice loss on tumor slices. The probability threshold (0.30) and minimum connected-region size (64 px) are chosen on validation scans only; each remaining region gets a bounding box.

**Skin.** Patients are split 1,439 / 308 / 309 *by patient*. Training uses all 417 melanoma images and 1,668 randomly sampled benign images; validation and test keep the real class ratio. A frozen MobileNetV3Small backbone (128 x 128 input) with a new sigmoid head is trained for 5 epochs. The decision cutoff (0.3317) maximises F2 on validation patients and is applied unchanged to test.

## Results (held-out test)
| Task | Result |
|---|---|
| Lung, baseline (5 epochs) | mean Dice 0.000 (predicted background only) |
| Lung, retrained + filtering | mean Dice **0.262** on the 36 tumor slices; best example Dice 0.81; **75%** false-alarm rate (27 of 36 tumor-free slices) |
| Skin | recall **57.3%** (47 of 82 melanoma images), precision **8.6%**, benign false-positive rate **10.7%** (502 of 4,706), average precision **0.1005** |

An always-benign classifier would reach 98.3% accuracy while missing every melanoma, so recall and precision are reported instead of accuracy. The lung test result is exploratory: the test scans were first used to evaluate the baseline, and that outcome motivated the retraining.

## Limitations
- Lung: 2-D slice-level results only (not full 3-D or patient level), frequent false alarms, and a test set balanced 50/50 between tumor and tumor-free slices (not the real-world ratio).
- Skin: low precision; ink marks and rulers may influence predictions and were not isolated; the model is a frozen backbone trained for only 5 epochs.
- Each model is evaluated on a single dataset, with no independent external validation.
- Future work: lung-region masking, skin-model fine-tuning and augmentation, evaluation on independent data.

## Data and references
- Medical Segmentation Decathlon: http://medicaldecathlon.com/ (Task 06 Lung). Please check the dataset license on the site before redistributing data; this repository links to the data instead of copying it.
- SIIM-ISIC Melanoma Classification 2020: https://challenge.isic-archive.com/challenges/ ; JPEG version used here: https://www.kaggle.com/datasets/cdeotte/jpeg-melanoma-256x256
- Ronneberger, Fischer & Brox (2015), *U-Net*: https://arxiv.org/abs/1505.04597
- Howard et al. (2019), *Searching for MobileNetV3*: https://arxiv.org/abs/1905.02244
