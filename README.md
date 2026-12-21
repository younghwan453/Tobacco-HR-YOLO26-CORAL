# Automated Quantification of Plant Hypersensitive Response

## Project Overview

Quantify visible hypersensitive response (HR) in *Nicotiana benthamiana* leaf images using PlantCV, vision-language-assisted annotation, YOLO26 segmentation and CORAL ordinal regression. Outputs include a region mask, a grade from HR0 to HR4 and an expected HR score on a 0–4 scale.

## Scientific Background

Plant hypersensitive response can involve localized cell death. Visible chlorosis and necrosis support a five-grade rubric covering healthy green tissue through dry necrosis and tissue collapse. [Tobacco hypersensitive cell death](https://www.plantphysiol.org/content/plantphysiol/138/3/1516.full.pdf) · [HR rubric](02_annotation/hr_grade_definitions.md)

## Experimental Workflow

We separated infiltration-site localization from severity grading to retain sites across the full range of visible tissue responses.

<p align="center">
  <img src="figures/Fig01_Workflow.png" width="750" alt="Image preprocessing, polygon annotation, site review and ordinal grading">
</p>

**Figure 1. Experimental workflow for quantifying the hypersensitive response.**

PlantCV preprocessing and manual review of Roboflow annotations yield graded infiltration-site polygons. Pooling grades produces single-class masks for YOLO26-seg, while the graded polygons provide training examples for CORAL. A separate branch links polygons to site-level ratings for review.

<details>
<summary>View the original workflow diagram</summary>

```mermaid
flowchart TD
    A["Leaf images"] --> P["PlantCV · color, scale and crop"]
    P --> R["Roboflow · Astra + SAM3 + manual review"]
    R --> E["Clean matching image and TXT names"]
    E --> G["HR0–HR4 ground-truth polygons"]
    G --> O["One-class HR_region masks"]
    O --> Y["YOLO26-seg"]
    G --> C["261127 · CORAL trained on GT polygon features"]
    Y --> S["Apply CORAL to YOLO polygons"]
    C --> S
    S --> H["HR0–HR4 and continuous score"]
    O --> B["Bounding boxes and pixel overlap"]
    T["Three-rater CSV"] --> B
    B --> Q["Site linkage and review"]
```

</details>

## PlantCV Preprocessing

The source records a nominal 0.1 mm/px target and prints results for the leaf_on_white crop. The [preprocessing runner](01_preprocessing/README.md) retains the original algorithms and configurable paths.

## VLM-assisted Polygon Annotation

The [annotation stage](02_annotation/README.md) records the researcher-reported Roboflow workflow and captures the export-name cleanup. The [five grade definitions](02_annotation/hr_grade_definitions.md) are preserved verbatim.

## YOLO26-seg Model

[YOLO26n-seg](03_yolo_segmentation/README.md) localizes one class, HR_region. This includes healthy HR0 infiltration sites. The checkpoint's logged train/validation/test cohort was the cropped dataset.

## Expert Rater Annotation and ROI Mapping

The [ROI audit](04_roi_label_mapping/README.md) reuses infiltration bounding boxes, actual mask overlap and median-grade linkage from 261124sam3.ipynb. The audit takes the median of three complete ratings and assigns NA if any rating is missing or if the maximum and minimum differ by at least two grades. The 261127 CORAL run used polygon class IDs directly, so the audit does not establish that NA sites were excluded from training. Sites and polygons with uncertain assignments are retained for review.

## CORAL Ordinal Regression

The [261127 implementation](05_coral_ordinal/README.md) uses Roboflow GT polygons and a 32-feature mask representation. It applies the same extractor to YOLO prediction masks. The score sums four ordered exceedance probabilities.

## Experimental Results

### Single-class segmentation

To localize infiltration sites independently of severity, we pooled HR0 through HR4 into a single lesion class. This definition includes HR0 sites without visible necrosis.

<p align="center">
  <img src="figures/Fig06_YOLO26_Segmentation.jpg" width="750" alt="Blue ground-truth masks and boxes on a validation leaf">
</p>

**Figure 6. Single-class lesion segmentation using YOLO26-seg.**

Blue masks delineate annotated infiltration sites on a validation leaf, and rectangles enclose the individual masks. The overlay shows ground-truth annotations from the validation label panel. All instances carry the same lesion label regardless of HR grade.

We tracked training and validation losses across epochs and evaluated localization and mask delineation separately on the validation split.

<p align="center">
  <img src="figures/Fig07_YOLO26_Performance.png" width="900" alt="YOLO26-seg losses and validation metrics for boxes and masks">
</p>

**Figure 7. Training and validation performance of YOLO26-seg.**

The first five columns show box, instance segmentation, classification, L1 and semantic segmentation losses for training (top) and validation (bottom). The remaining panels report precision, recall and mean average precision for bounding boxes (B, top) and masks (M, bottom). mAP50 uses an intersection-over-union threshold of 0.50, whereas mAP50–95 averages over thresholds from 0.50 to 0.95 in increments of 0.05. Blue points show epoch values and dotted orange lines show smoothed trends.

### Ordinal HR severity prediction

We trained Consistent Rank Logits (CORAL) ordinal regression on features extracted from manually graded Roboflow polygons. At inference, we extracted the same 32 features from each YOLO26-seg mask to predict one of five ordered grades (HR0, HR1, HR2, HR3 or HR4).

<p align="center">
  <img src="figures/Fig08_YOLO26_CORAL_Prediction.png" width="900" alt="Original leaf and six predicted regions with ordinal grades and continuous scores">
</p>

**Figure 8. HR severity prediction using the integrated YOLO26-seg and CORAL pipeline.**

The original validation image (left) is paired with predictions for six segmented regions (right). Each label gives the predicted grade and the expected HR score, calculated as the sum of four grade-exceedance probabilities. The color scale represents continuous severity from 0 to 4.

To assess ordinal learning independently of segmentation errors, we monitored CORAL on 391 training and 48 validation polygons with annotated boundaries. The training curves and the archived confusion matrix below come from separate runs.

<p align="center">
  <img src="figures/Fig09_CORAL_Training.png" width="900" alt="Four CORAL learning curves with the selected epoch marked at 247">
</p>

**Figure 9. Training and validation dynamics of CORAL on annotated polygons.**

Panels A–D show cumulative binary cross-entropy (BCE), mean absolute error (MAE) in grades, quadratic weighted kappa (QWK) and exact-grade accuracy, respectively. Blue and orange curves represent training and validation over 250 epochs. Dashed lines mark epoch 247, when validation BCE reached its minimum in this run.

For the [archived CORAL run](05_coral_ordinal/README.md), we compared the checkpoint selected at epoch 237 with manual grades on the same validation split. The [aggregate results](results/A_aggregate.json) quantify agreement across grades.

<p align="center">
  <img src="figures/Fig10_CORAL_Evaluation.png" width="750" alt="Manual versus predicted HR grades with 37 diagonal counts among 48 validation polygons">
</p>

**Figure 10. Agreement between manual and predicted HR grades on validation polygons.**

Rows indicate manual HR grades and columns indicate CORAL predictions for 48 ground-truth polygons from eight validation images. Predictions matched 37 grades exactly (77.08% accuracy), and all 11 errors involved adjacent grades. Grade MAE was 0.2292 and QWK was 0.9530. These estimates describe validation with annotated boundaries and do not measure end-to-end test performance.

### Summary of experimental results

| Evaluation | Result |
|---|---|
| One-class YOLO, Crop Test, 8 images and 49 polygons | Mask mAP50 0.8941203, Mask mAP50–95 0.7555295 |
| 261127 CORAL, Roboflow GT validation, 48 polygons | Accuracy 77.08%, grade MAE 0.2292, QWK 0.9530 |
| Rater/ROI mapping | 86 images, 516 site rows, 514 consensus grades |

See [YOLO](results/yolo_metrics.md), [CORAL](results/coral_metrics.md), and the [ROI audit counts](results/roi_mapping_aggregate.json).

## Reproducibility

The [methodology](docs/methodology.md) identifies source notebooks and cell ranges. See the [environment and artifact guide](docs/reproducibility.md), [experimental protocol](docs/experimental_protocol.md) and [validation report](docs/validation.md).

## Installation and Usage

Install an appropriate PyTorch/TorchVision build, then run `python -m pip install -r requirements.txt`. For PlantCV, use a separate environment with the dependency versions in the [stage README](01_preprocessing/README.md). Run the following examples from the repository root with the indicated local files.

```sh
python 02_annotation/clean_roboflow_names.py private_data/roboflow_export
python 03_yolo_segmentation/evaluate_yolo26.py --dataset private_data/crop_dataset --weights private_data/yolo_best.pt --output private_data/test_recheck
python 04_roi_label_mapping/validate_labels.py --dataset private_data/crop_dataset --ratings private_data/ratings.csv
python 05_coral_ordinal/evaluate_coral.py private_data/features_valid_gt.csv --checkpoint private_data/coral_gt_best.pt
python -m pytest -q
```

The [five-class dataset](261127_my_images) contains 86 leaf photographs and matching YOLO polygon labels from [Leaf Infiltration and HR Lesions](https://universe.roboflow.com/-k8jsi/leaf-infiltration-and-hr-lesions) (CC BY 4.0). The original split contains 70 training, eight validation and eight test images. This export supports CORAL training. The single-class YOLO results above used a separate cropped dataset.

To fit CORAL, run the following command with a new output directory. Omit `--train` to extract features only.

```sh
python 05_coral_ordinal/train_coral_gt.py --dataset 261127_my_images --output private_data/coral_run --train
```

The remaining workflow examples require the corresponding local inputs. Original notebooks, rater records and model checkpoints remain private.

## Limitations

The exact Roboflow prompts and per-image color-scale lineage remain unavailable. The available test is small, and split checks operate on names and exact bytes. The 261127 experiment documents GT validation and separate YOLO inference. Integrated five-class instance-mask mAP remains unevaluated.

## References

- [PlantCV color correction](https://docs.plantcv.org/en/v4.11/transform_correct_color/)
- [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26)
- [Cao, Mirjalili and Raschka, Rank-consistent ordinal regression](https://arxiv.org/abs/1901.07884)
