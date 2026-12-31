# Coated-Steel Corrosion Segmentation

**A pixel-annotated image dataset and deep learning benchmark for
corrosion segmentation in heavy-duty coatings on steel structures.**

\---

## Overview

This repository provides the dataset and implementation associated with
the study:

*"Beyond in-domain accuracy: Cross-coating generalization and
coverage-threshold assessment of corrosion segmentation in heavy-duty
coatings of steel structures."*

The study investigates pixel-level segmentation of visible corrosion on
coated steel surfaces using RGB images. It evaluates four semantic
segmentation models under specimen-level cross-validation and two
out-of-distribution evaluation protocols: leave-one-coating-out (LOCO)
and leave-one-defect-level-out (LODO).

The dataset contains **526 images from 20 physical specimens and four
coating systems**, with pixel-level annotations and specimen-level
traceability. It includes 506 corrosion-containing images and 20
background-only images.

## Dataset

### Dataset composition

The dataset was collected from 20 coated-steel specimens representing
four heavy-duty coating systems, with five specimens per coating system.

Coating system     Code   Number of specimens

\---

Fluorocarbon         1F                     5
Urethane             2U                     5
Polysiloxane         3S                     5
Ceramic              4C                     5
**Total**                              **20**

The image dataset consists of:

* **526 RGB images** in total
* **506 corrosion-containing images**
* **20 background-only images**
* Pixel-level corrosion annotations
* Specimen-level identifiers to support specimen-independent data
partitioning

The annotations represent visible rust regions on coated steel surfaces,
following the annotation criteria described in the associated
manuscript.

### Dataset access

The dataset is available in this repository:

[GitHub
repository](https://github.com/quangtai-ta/steel-coating-corrosion-segmentation)

Please refer to the repository files for the available image data,
annotations, and associated materials.

## Evaluated models

Four segmentation architectures were evaluated:

* **SegFormer** with a MiT-B0 encoder
* **U-Net++** with a MobileNetV2 backbone
* **DeepLabV3+** with a MobileNetV2 backbone
* **Mask2Former** with a Swin-Tiny backbone

## Evaluation protocols

The study uses three evaluation protocols to examine segmentation
performance and generalization.

### 1\. Five-fold specimen-level cross-validation

The dataset is partitioned at the specimen level to prevent images from
the same physical specimen from being distributed across different data
subsets. This protocol assesses performance on held-out specimens from
the represented coating systems.

### 2\. Leave-one-coating-out (LOCO)

In each LOCO fold, one coating system is held out from model development
and used for testing. The remaining coating systems are used for
training and validation. This protocol evaluates generalization to an
unseen coating system.

### 3\. Leave-one-defect-level-out (LODO)

In each LODO fold, one initial-defect level is excluded from training
and validation and reserved for testing. This protocol evaluates
generalization to an unseen initial-defect level.

## Evaluation metrics

Segmentation performance is assessed using:

* Dice coefficient
* Intersection over Union (IoU)
* Precision
* Recall

Coverage estimation is assessed using:

* Coverage mean absolute error (MAE)
* Signed coverage bias

The study also examines threshold-based classification using a **5%
reference corrosion-coverage threshold**. Further details of the metric
definitions, data partitioning, and statistical analyses are provided in
the manuscript.

## Computational environment

The experiments were conducted using PyTorch and associated deep
learning and image-processing libraries. The main experimental
environment included:

* Python 3.9
* CUDA 11.8
* Four NVIDIA RTX 3090 GPUs (24 GB memory each)
* Intel Xeon Gold 6226R CPU
* 192 GB system memory

For exact package versions and implementation details, please consult
the configuration and source files included in this repository, together
with the associated manuscript.

## Reproducibility

Specimen-level identifiers are retained to support data partitioning
without mixing images from the same physical specimen across subsets.
The manuscript describes the training procedures, evaluation protocols,
metric definitions, and statistical analyses.

Please cite the associated publication when using this dataset or code
in academic work.

## Citation

If you use this dataset or the associated code, please cite the
following study:

> Ta, Q. T., Huh, J., Le, C. P. V., Huynh, T.-C., Lee, S.-H., \& Kim,
> I.-T. "Beyond in-domain accuracy: Cross-coating generalization and
> coverage-threshold assessment of corrosion segmentation in heavy-duty
> coatings of steel structures." \\\[Publication details to be added after
> publication.\\]

## 

