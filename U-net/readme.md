# U-Net for Marine Debris and Algae Segmentation on MARIDA

**From the original baseline to hard-negative mining with a fixed decision threshold**

## Summary

We trained the official MARIDA U-Net on five consolidated sea-surface classes and then tried to correct its main weakness, the large number of pixels wrongly labelled Marine Debris. Four changes were tested one at a time on validation data. The best was hard-negative mining (Experiment D), later combined with a fixed probability threshold of 0.50 (D + T 0.50).

On the test set, averaged over three training seeds, D + T 0.50 raised Marine Debris precision from 0.379 to 0.504 and F1 from 0.524 to 0.623 relative to the baseline. Mean recall fell from 0.856 to 0.818. Algae F1 stayed high (0.977 for the baseline, 0.966 for D + T 0.50). Macro F1 rose from 0.855 to 0.872. The Random Forest previously trained on the same classes still scores higher (macro F1 0.910).

## 1. Objective and experimental setup

### 1.1 Objective

The goal is *semantic segmentation*, which assigns a class to every pixel of a satellite image. Two classes matter most:

- **Marine Debris** is the pollution target. It is rare and often covers only a few pixels. A missed pixel is undetected pollution, while a false detection wastes follow-up effort, so both precision and recall matter.
- **Algae** (floating *Sargassum*) also forms bright patches and lines on the water. It must be recognised reliably so that natural material is not reported as pollution.

### 1.2 Dataset and classes

MARIDA [1] contains Sentinel-2 image patches of 256 × 256 pixels with 15 annotated classes. The annotation is sparse: most pixels have no label. Following the class scheme already used for our Random Forest and MariNeXt models, the 15 classes were merged into five:

| ID | Class | Original MARIDA classes | Train pixels | Validation pixels | Test pixels |
|---|---|---|---|---|---|
| 1 | Marine Debris | Marine Debris | 1,943 | 1,075 | 381 |
| 2 | Algae | Dense and Sparse Sargassum | 1,961 | 1,552 | 1,641 |
| 3 | Water | Marine, Turbid, Shallow and Mixed Water, Foam, Waves, Wakes, Cloud Shadows | 201,866 | 64,216 | 65,738 |
| 4 | Sediment-Laden Water | Sediment-Laden Water | 154,335 | 125,565 | 93,037 |
| 5 | Non-Pollutants | Natural Organic Material, Ship | 4,012 | 1,432 | 1,223 |
| 0 | Ignored | Clouds and all unlabelled pixels | – | – | – |

Pixels with ID 0 remain in the input image, so the network sees them as context, but they are excluded from the loss, the class weights and every metric.

**Label reconstruction.** The label files in our local dataset copy (`MARIDA_5Class`) already held an older grouping in which Sediment-Laden Water was merged into Water, so the mapping above could not be derived from them. The original 15-class labels were therefore rebuilt from the annotation polygons supplied with the dataset. The result was accepted only after it matched the labelled area of every patch and all 45 pixel counts (15 classes × 3 splits) reported by our earlier Random Forest and MariNeXt experiments.

**Splits.** The official split was used: 694 training, 328 validation and 359 test patches, from 36, 12 and 15 scenes. No patch or scene is shared between splits.

### 1.3 Input, model and training configuration

| Item | Setting |
|---|---|
| Input | 11 Sentinel-2 bands: B1–B8, B8A, B11, B12 |
| Preprocessing | Missing values replaced by the band mean, then (value − mean) / standard deviation with the official MARIDA training statistics |
| Model | Official MARIDA U-Net, 16 base channels, 5 outputs, 840,997 parameters |
| Initialisation | Random, no pretrained weights |
| Optimiser | Adam, learning rate 2 × 10⁻⁴, reduced tenfold after epoch 40, weight decay 0 |
| Length | 45 epochs, batch size 5, 139 batches per epoch, no early stopping |
| Hardware | 2-core CPU; the first baseline run took 72 minutes |

These settings were the same in all experiments. Only the change named in each experiment differs.

### 1.4 Evaluation metrics

- **Precision**: the share of pixels predicted as a class that truly belong to it. Low precision means many *false positives* (false alarms).
- **Recall**: the share of a class's true pixels that were found. Low recall means many *false negatives* (missed pixels).
- **F1-score**: the harmonic mean of precision and recall.
- **IoU** (intersection over union): correct pixels divided by all pixels that are either predicted as or truly in the class.
- **Macro F1**: the unweighted mean of the five class F1-scores, so rare classes count as much as common ones.
- **Pixel accuracy**: the share of all labelled pixels classified correctly. Water and Sediment-Laden Water make up about 98% of the labelled pixels, so accuracy stays near 0.99 even when Marine Debris is poorly classified. It is reported but not used for decisions.

## 2. Original U-Net baseline

**Why this baseline.** The U-Net [2] released with MARIDA is an established reference for this dataset and, unlike a pixel-wise classifier, uses the spatial surroundings of each pixel. Its architecture and training recipe were kept unchanged so that later differences can be traced to our own modifications.

**Architecture.** A U-Net first compresses the image through four downsampling steps to capture context (encoder) and then restores the resolution through four upsampling steps (decoder). Skip connections pass fine detail directly from encoder to decoder. Each block has two 3 × 3 convolutions with batch normalisation and ReLU activation.

**Loss.** The official weighted cross-entropy was used. *Cross-entropy* penalises low probability for the correct class; the weights make rare classes count more. Each weight is 1 / ln(1.03 + p), where p is the class share of the labelled training pixels. The resulting weights are 28.80 (Marine Debris), 28.76 (Algae), 2.17 (Water), 2.67 (Sediment-Laden Water) and 24.88 (Non-Pollutants).

**Augmentation and prediction.** Training patches were rotated by a random multiple of 90° and flipped horizontally at random. At prediction time each pixel receives the class with the highest probability (*arg-max*), from a single pass through the network.

**Checkpoint selection.** The model was saved after every epoch, and the epoch with the highest validation macro F1 was kept. For the first run (seed 0) this was epoch 45.

**Validation result (single run, seed 0)**

| Class | Precision | Recall | F1 | IoU | Pixels |
|---|---|---|---|---|---|
| Marine Debris | 0.689 | 0.822 | 0.750 | 0.600 | 1,075 |
| Algae | 0.989 | 0.942 | 0.965 | 0.932 | 1,552 |
| Water | 0.994 | 0.996 | 0.995 | 0.990 | 64,216 |
| Sediment-Laden Water | 1.000 | 0.999 | 1.000 | 0.999 | 125,565 |
| Non-Pollutants | 0.900 | 0.791 | 0.842 | 0.727 | 1,432 |
| **Macro average** | 0.914 | 0.910 | **0.910** | 0.849 | 193,840 |

Pixel accuracy: 0.9952.

**Test result (single run, seed 0)**

| Class | Precision | Recall | F1 | IoU | Pixels |
|---|---|---|---|---|---|
| Marine Debris | 0.328 | 0.843 | 0.472 | 0.309 | 381 |
| Algae | 0.981 | 0.964 | 0.972 | 0.946 | 1,641 |
| Water | 0.993 | 0.989 | 0.991 | 0.983 | 65,738 |
| Sediment-Laden Water | 0.999 | 0.998 | 0.998 | 0.997 | 93,037 |
| Non-Pollutants | 0.906 | 0.778 | 0.837 | 0.719 | 1,223 |
| **Macro average** | 0.841 | 0.914 | **0.854** | 0.791 | 162,020 |

Pixel accuracy: 0.9919.

Algae, Water and Sediment-Laden Water were classified well. Marine Debris was the clear weakness: 84% of its test pixels were found, but only about one in three predicted debris pixels was correct.

## 3. Analysis of baseline limitations

The saved baseline was analysed without retraining, which led to four findings.

**1. The loss favours Marine Debris.** Debris is only 0.53% of the training pixels, which alone would make a model under-predict it. The class weights reverse this: an error on a debris pixel costs about 13 times as much as an error on a Water pixel. Dividing the weights back out of the validation probabilities raised debris precision from 0.69 to 0.81 and lowered recall from 0.82 to 0.64, which confirms the bias.

**2. A few look-alike surfaces cause most false positives.** The table shows the share of each original class that the baseline labelled Marine Debris.

| Original class | Train | Validation | Test |
|---|---|---|---|
| Foam (part of Water) | 38% | 39% | 43% |
| Waves (part of Water) | 2.9% | 0.4% | 12.2% |
| Ship (part of Non-Pollutants) | 8.8% | 7.3% | 11.5% |
| Natural Organic Material (part of Non-Pollutants) | 34% | 93% | 57% |

Foam, Waves and Ship produced 529 of the 659 debris false positives on the test set. Foam and Waves sit inside the large Water class and inherit its low weight, so confusing them with debris costs the model little during training.

**3. The test set is harder for debris.** Precision fell from 0.689 on validation to 0.328 on test. Debris is rarer in the test set (0.24% of labelled pixels against 0.55%). With validation error rates and the test class sizes, precision would already fall to about 0.45. In addition, all 227 Waves errors came from a single test scene (`4-3-18_50LLR`), whereas validation contains only one scene with Waves.

**4. Missed debris is small and faint.** Of the 60 missed test pixels, 58 belonged to debris patches of three pixels or fewer, and 59 were labelled Water.

These findings defined the next step: reduce false positives on look-alike surfaces without losing too much recall. They also suggested four remedies, acting on the decision rule (A), the loss function (B, C) or the specific confusing pixels (D).

## 4. Improvement experiments

The experiments were labelled A to D when they were planned, but were **run in the order A, D, C, B**, and are described in that order. After the threshold (A), which needs no training, D came next because it targets the observed errors most directly.

All results in this section are **validation results from a single run (seed 0)**. Each retrained experiment changed only the loss function and started from the same initial weights and patch order as the baseline. With its added term switched off, the training script for D reproduced the baseline weights exactly after two epochs.

**Per-class validation results, seed 0 (precision / recall / F1 / IoU)**

| Configuration | Marine Debris | Algae | Water | Sediment-Laden Water | Non-Pollutants | Macro F1 | Pixel accuracy |
|---|---|---|---|---|---|---|---|
| Baseline | .689 / .822 / .750 / .600 | .989 / .942 / .965 / .932 | .994 / .996 / .995 / .990 | 1.000 / .999 / 1.000 / .999 | .900 / .791 / .842 / .727 | 0.910 | 0.9952 |
| A: T = 0.60 | .774 / .772 / .773 / .630 | .982 / .950 / .966 / .934 | .993 / .996 / .995 / .990 | 1.000 / .999 / 1.000 / .999 | .873 / .819 / .845 / .732 | 0.916 | 0.9954 |
| D: hard negatives | .797 / .848 / .822 / .698 | .985 / .961 / .973 / .947 | .998 / .993 / .996 / .991 | 1.000 / 1.000 / 1.000 / 1.000 | .764 / .902 / .827 / .706 | 0.924 | 0.9958 |
| C: CE + Dice | .743 / .768 / .755 / .607 | .994 / .936 / .964 / .930 | .989 / .995 / .992 / .984 | 1.000 / .997 / .998 / .997 | .809 / .839 / .823 / .700 | 0.907 | 0.9933 |
| B: focal loss | .746 / .775 / .760 / .613 | .953 / .946 / .949 / .903 | .963 / .992 / .978 / .956 | 1.000 / .982 / .991 / .982 | .737 / .873 / .799 / .666 | 0.896 | 0.9834 |
| D + T 0.50 | .841 / .829 / .835 / .716 | .982 / .967 / .975 / .951 | .998 / .994 / .996 / .991 | 1.000 / 1.000 / 1.000 / 1.000 | .751 / .906 / .821 / .697 | 0.925 | 0.9959 |

**Validation pixels wrongly labelled Marine Debris, seed 0**

| True label of the pixel | Pixels | Baseline | A | D | C | B | D + T 0.50 |
|---|---|---|---|---|---|---|---|
| Foam | 369 | 144 | 81 | 42 | 28 | 34 | 23 |
| Ship | 1,340 | 98 | 64 | 32 | 72 | 54 | 27 |
| Natural Organic Material | 92 | 86 | 70 | 76 | 87 | 81 | 76 |
| Waves | 987 | 4 | 1 | 2 | 6 | 21 | 0 |
| **All false positives** | | 399 | 243 | 232 | 286 | 283 | 169 |

### 4.1 Experiment A: threshold tuning

**Change and reason.** Arg-max can label a pixel Marine Debris even at a low probability. Because the loss inflates debris probabilities, a minimum probability T was required; below it, the pixel receives its second most probable class. The baseline model itself was not changed.

**Method.** Thresholds from 0.50 to 0.95 in steps of 0.05 were compared on validation. The rule was to take the highest macro F1 among settings with debris recall of at least 0.77. This recall floor was chosen after a first look at the validation threshold curve, so the choice is slightly optimistic.

**Result and decision.** T = 0.60 was selected. It removed 39% of the false positives (399 to 243) but reduced recall from 0.822 to 0.772. Thresholding trades recall for precision and does not teach the model anything new. It was **kept as a reference** while the retraining experiments addressed the cause.

### 4.2 Experiment D: hard-negative mining

**Change and reason.** *Hard negatives* are pixels of other classes that the model mistakes for the target. Training was made to concentrate on exactly these pixels.

**Method.** In every batch, training pixels whose original class is Waves, Foam, Ship or Natural Organic Material and which the current model labelled Marine Debris counted three times in the loss. The five output classes were unchanged. The factor of 3 was set in advance and not tuned.

**Result and decision.** D was the only experiment that improved debris precision (0.689 to 0.797) and recall (0.822 to 0.848) together. Its macro F1 was also the highest of the retrained models. Ship false positives fell from 98 to 32 and Foam from 144 to 42. Non-Pollutants precision dropped from 0.900 to 0.764, partly because many Foam pixels moved to that class. D was **retained**.

### 4.3 Experiment C: cross-entropy plus Dice loss

**Change and reason.** *Dice loss* measures the overlap between predicted and true pixels of each class, so it penalises false positives relative to the size of the class and is less dominated by large classes.

**Method.** A Dice term, averaged over the five classes and computed on the labelled pixels of each batch, was added to the baseline loss with equal weight.

**Result and decision.** Debris precision rose to 0.743 but recall fell to 0.768, and macro F1 (0.907) was slightly below the baseline. The result was also unstable: over the last five epochs, debris precision averaged only 0.561, against 0.613 for the baseline. C separated Foam from debris well but was **rejected** because it gave no overall gain.

### 4.4 Experiment B: focal loss

**Change and reason.** *Focal loss* [3] reduces the influence of pixels that are already classified confidently, so that training concentrates on difficult ones.

**Method.** The baseline loss of each pixel was multiplied by (1 − p)², where p is the predicted probability of the true class. The class weights were kept.

**Result and decision.** Debris F1 changed little (0.760), while macro F1 fell to 0.896, the lowest of all experiments, and 2,214 Sediment-Laden Water pixels were labelled Water (71 for the baseline). Focal loss emphasises all difficult pixels, not only debris false positives, and it kept the weighting that favours debris. B was **rejected**.

### 4.5 Selecting D and adding the 0.50 threshold

To compare models independently of any threshold, we used *average precision*, which summarises precision over all recall levels. D scored 0.861, against 0.824 for B, 0.820 for the baseline and 0.775 for C. D was therefore better at separating debris, not merely stricter.

The threshold rule of Experiment A was then applied to D's own validation probabilities, because retraining changes their scale. It selected T = 0.50, which raised debris precision to 0.841 with recall at 0.829 and gave the highest debris F1 (0.835). This combination is called **D + T 0.50**.

![Validation precision-recall curves for Marine Debris, seed 0](U_net_MARIDA_revised/comparison/val_precision_recall.png)

*Figure 1. Validation precision and recall for Marine Debris, seed 0. Circles mark arg-max, triangles the selected thresholds.*

## 5. Multi-seed evaluation

**Why three seeds.** A *seed* fixes the random initial weights, patch order and augmentation. A single run can be lucky, and the baseline's debris precision alone varied between 0.51 and 0.70 over its last 15 epochs. The baseline and D were therefore also trained with seeds 1 and 2. Using the same seeds for both gives pairs that start from identical weights and see the patches in the same order, so differences within a pair are less affected by chance in the starting point. The threshold stayed at 0.50 for every seed.

**Validation results, mean ± standard deviation over three seeds**

| Class | Configuration | Precision | Recall | F1 | IoU |
|---|---|---|---|---|---|
| Marine Debris | Baseline | 0.710 ± 0.027 | 0.813 ± 0.040 | 0.758 ± 0.029 | 0.611 ± 0.038 |
|  | D | 0.772 ± 0.024 | 0.832 ± 0.014 | 0.801 ± 0.019 | 0.668 ± 0.027 |
|  | D + T 0.50 | 0.839 ± 0.004 | 0.793 ± 0.031 | 0.815 ± 0.017 | 0.688 ± 0.024 |
| Algae | Baseline | 0.990 ± 0.005 | 0.930 ± 0.044 | 0.959 ± 0.021 | 0.921 ± 0.039 |
|  | D | 0.943 ± 0.038 | 0.947 ± 0.017 | 0.945 ± 0.026 | 0.896 ± 0.048 |
|  | D + T 0.50 | 0.939 ± 0.039 | 0.958 ± 0.012 | 0.949 ± 0.025 | 0.903 ± 0.046 |
| Water | Baseline | 0.994 ± 0.003 | 0.995 ± 0.001 | 0.994 ± 0.001 | 0.988 ± 0.002 |
|  | D | 0.997 ± 0.001 | 0.992 ± 0.003 | 0.995 ± 0.001 | 0.990 ± 0.003 |
|  | D + T 0.50 | 0.997 ± 0.001 | 0.993 ± 0.003 | 0.995 ± 0.001 | 0.990 ± 0.003 |
| Sediment-Laden Water | Baseline | 1.000 ± 0.000 | 0.999 ± 0.001 | 0.999 ± 0.000 | 0.998 ± 0.001 |
|  | D | 0.999 ± 0.001 | 0.999 ± 0.000 | 0.999 ± 0.001 | 0.998 ± 0.002 |
|  | D + T 0.50 | 0.999 ± 0.001 | 0.999 ± 0.000 | 0.999 ± 0.001 | 0.998 ± 0.002 |
| Non-Pollutants | Baseline | 0.813 ± 0.076 | 0.812 ± 0.062 | 0.810 ± 0.034 | 0.681 ± 0.048 |
|  | D | 0.787 ± 0.040 | 0.894 ± 0.011 | 0.837 ± 0.017 | 0.720 ± 0.026 |
|  | D + T 0.50 | 0.762 ± 0.039 | 0.902 ± 0.007 | 0.826 ± 0.020 | 0.703 ± 0.029 |

| Configuration | Macro F1 | Mean IoU | Pixel accuracy |
|---|---|---|---|
| Baseline | 0.904 ± 0.008 | 0.840 ± 0.010 | 0.9944 ± 0.0009 |
| D | 0.915 ± 0.008 | 0.855 ± 0.012 | 0.9949 ± 0.0012 |
| D + T 0.50 | 0.917 ± 0.008 | 0.857 ± 0.013 | 0.9949 ± 0.0012 |

**Marine Debris.** D + T 0.50 improved debris precision in every seed (+0.152, +0.141, +0.093) and F1 in every seed (+0.085, +0.074, +0.013). D without the threshold was less consistent: its F1 gain was +0.072, +0.064 and −0.007.

**Algae.** Mean F1 was slightly lower with D (0.945) and D + T 0.50 (0.949) than with the baseline (0.959). Mean recall rose, but precision fell in all three seeds.

**Trade-offs.** Non-Pollutants gained recall in every seed, while its mean precision was lower and its F1 showed no consistent change. The extra seeds also corrected an impression from seed 0: the baseline moves Foam into Non-Pollutants as well (5, 141 and 206 pixels in seeds 0, 1 and 2), so this is not a specific side effect of D.

**Thresholding alone did not generalise.** Applying the 0.60 threshold of Experiment A to all three baseline models gave a mean debris recall of 0.700 ± 0.112 and a mean F1 of 0.746 ± 0.063, below the unmodified baseline (0.758 ± 0.029). Experiment A was therefore **rejected as a final configuration**. D + T 0.50 scored higher in debris F1 than the thresholded baseline in all three seeds.

## 6. Final test evaluation

### 6.1 Protocol

Before the test patches were loaded for this comparison, the following were recorded in `test_evaluation/protocol.json`: the three configurations, the seeds, the threshold of 0.50 and the checksums of the six checkpoints, each chosen by validation macro F1. The evaluation was run once, and nothing was adjusted afterwards.

One qualification applies. The seed 0 baseline had already been tested in Section 2, and its test errors were part of the analysis in Section 3. No parameter, threshold or checkpoint was chosen on test data, but the choice of which surfaces to mine in D was informed partly by those errors. All of them except Waves were also prominent in the training and validation errors.

### 6.2 Results

**Test results, mean ± standard deviation over three seeds**

| Class | Configuration | Precision | Recall | F1 | IoU |
|---|---|---|---|---|---|
| Marine Debris | Baseline | 0.379 ± 0.063 | 0.856 ± 0.013 | 0.524 ± 0.062 | 0.356 ± 0.058 |
|  | D | 0.396 ± 0.039 | 0.863 ± 0.065 | 0.541 ± 0.030 | 0.371 ± 0.028 |
|  | D + T 0.50 | 0.504 ± 0.009 | 0.818 ± 0.081 | 0.623 ± 0.026 | 0.453 ± 0.027 |
| Algae | Baseline | 0.983 ± 0.014 | 0.972 ± 0.010 | 0.977 ± 0.006 | 0.956 ± 0.011 |
|  | D | 0.954 ± 0.027 | 0.983 ± 0.007 | 0.968 ± 0.016 | 0.939 ± 0.031 |
|  | D + T 0.50 | 0.948 ± 0.029 | 0.986 ± 0.005 | 0.966 ± 0.016 | 0.935 ± 0.031 |
| Water | Baseline | 0.989 ± 0.006 | 0.990 ± 0.000 | 0.989 ± 0.003 | 0.979 ± 0.006 |
|  | D | 0.998 ± 0.001 | 0.984 ± 0.010 | 0.991 ± 0.005 | 0.982 ± 0.010 |
|  | D + T 0.50 | 0.998 ± 0.001 | 0.985 ± 0.010 | 0.992 ± 0.005 | 0.983 ± 0.009 |
| Sediment-Laden Water | Baseline | 1.000 ± 0.000 | 0.994 ± 0.005 | 0.997 ± 0.002 | 0.993 ± 0.004 |
|  | D | 0.997 ± 0.004 | 0.999 ± 0.000 | 0.998 ± 0.002 | 0.996 ± 0.005 |
|  | D + T 0.50 | 0.997 ± 0.004 | 0.999 ± 0.000 | 0.998 ± 0.002 | 0.996 ± 0.005 |
| Non-Pollutants | Baseline | 0.786 ± 0.103 | 0.802 ± 0.049 | 0.790 ± 0.044 | 0.655 ± 0.061 |
|  | D | 0.740 ± 0.092 | 0.864 ± 0.028 | 0.794 ± 0.039 | 0.660 ± 0.054 |
|  | D + T 0.50 | 0.708 ± 0.098 | 0.875 ± 0.026 | 0.779 ± 0.047 | 0.640 ± 0.065 |

| Configuration | Macro F1 | Mean IoU | Pixel accuracy |
|---|---|---|---|
| Baseline | 0.855 ± 0.014 | 0.788 ± 0.016 | 0.9900 ± 0.0028 |
| D | 0.858 ± 0.013 | 0.789 ± 0.017 | 0.9915 ± 0.0039 |
| D + T 0.50 | 0.872 ± 0.007 | 0.801 ± 0.012 | 0.9921 ± 0.0037 |

**Marine Debris.** D + T 0.50 improved precision in every seed (+0.186, +0.143, +0.047) and F1 in every seed (+0.172, +0.087, +0.038). With only three seeds, the 95% confidence interval of the mean F1 gain (−0.07 to +0.27) still includes zero, so the gain is consistent but not statistically established. Recall was uneven: it changed little in seeds 0 and 2 but fell from 0.856 to 0.724 in seed 1. D alone did not give a reliable gain, with F1 changes of +0.091, +0.047 and −0.087.

![Test confusion matrices for all configurations and seeds](U_net_MARIDA_revised/test_evaluation/results/test_confusion_matrices.png)

*Figure 2. Test confusion matrices. Rows are true classes; cells show pixel counts and row percentages.*

### 6.3 False positives

**Test pixels wrongly labelled Marine Debris, mean ± standard deviation over three seeds**

| True label of the pixel (test pixels) | Baseline | D | D + T 0.50 |
|---|---|---|---|
| Waves (1,865) | 147 ± 70 | 147 ± 64 | 85 ± 30 |
| Foam (387) | 113 ± 48 | 76 ± 15 | 53 ± 20 |
| Ship (1,174) | 112 ± 35 | 74 ± 22 | 59 ± 20 |
| Natural Organic Material (49) | 36 ± 7 | 35 ± 6 | 30 ± 3 |
| **All false positives** | 548 ± 130 | 510 ± 113 | 307 ± 31 |

Hard-negative mining lowered the mean number of Foam and Ship errors, and the threshold lowered them further. Waves behaved differently: mining alone left the mean unchanged, and only the threshold reduced it. This fits the data, because the Waves pixels mistaken for debris in training all came from one scene and offered little variety to learn from.

### 6.4 Algae, Non-Pollutants and patch boundaries

**Algae.** F1 changed by +0.013, −0.019 and −0.026 across the seeds with D + T 0.50. Confusion with Marine Debris was small in both directions: on average 7 debris pixels were labelled Algae and 3 Algae pixels were labelled debris.

**Patch-boundary errors.** The Algae decrease in seeds 1 and 2 has one specific cause. In each of these two D models, 74 Sediment-Laden Water pixels were labelled Algae, all in a single column at the right edge of one patch (`14-9-18_16PCC_10`). Similar border errors occurred on validation. Without these pixels, Algae F1 would be 0.978 and 0.979, level with the baseline mean of 0.977. A likely reason is that the network has less surrounding context at patch borders. All reported results include these pixels.

**Non-Pollutants.** Recall rose from 0.802 to 0.875, while precision fell from 0.786 to 0.708, leaving F1 slightly lower (0.779 against 0.790). Some pixels no longer called debris are assigned to this class instead of their correct one.

### 6.5 Comparison with Random Forest and MariNeXt

| Test, precision / recall / F1 / IoU | U-Net D + T 0.50 (mean of 3 seeds) | Random Forest (1 run) | MariNeXt (1 run) |
|---|---|---|---|
| Marine Debris | 0.504 / 0.818 / 0.623 / 0.453 | 0.669 / 0.906 / 0.769 / 0.625 | 0.229 / 0.759 / 0.352 / 0.214 |
| Algae | 0.948 / 0.986 / 0.966 / 0.935 | 0.990 / 0.972 / 0.981 / 0.963 | 0.997 / 0.978 / 0.987 / 0.975 |
| Water | 0.998 / 0.985 / 0.992 / 0.983 | 0.996 / 0.985 / 0.990 / 0.981 | 0.998 / 0.984 / 0.991 / 0.982 |
| Sediment-Laden Water | 0.997 / 0.999 / 0.998 / 0.996 | 0.992 / 0.999 / 0.996 / 0.992 | 1.000 / 1.000 / 1.000 / 1.000 |
| Non-Pollutants | 0.708 / 0.875 / 0.779 / 0.640 | 0.813 / 0.814 / 0.813 / 0.685 | 0.753 / 0.801 / 0.777 / 0.635 |
| **Macro F1** | 0.872 | 0.910 | 0.821 |
| **Pixel accuracy** | 0.9921 | 0.9915 | 0.9911 |

All three models use the same five classes, split and 162,020 test pixels, but the comparison is not fully controlled:

- **Runs:** U-Net values are means over three seeds. Random Forest and MariNeXt were each run once.
- **Input:** U-Net and MariNeXt use the 11 bands. The Random Forest uses 25 features per pixel (the bands, 8 spectral indices and 6 texture measures) and weights training pixels by annotation confidence.
- **Training and prediction:** MariNeXt was trained for 80 epochs with copy-paste augmentation and weight averaging, and combines eight transformed views of each patch (test-time augmentation). U-Net uses a single view. With a single view, MariNeXt's macro F1 is 0.808.

The Random Forest remains the strongest model for Marine Debris and macro F1. The final U-Net is ahead of the available MariNeXt run on both, while Algae F1 is above 0.96 for all three models.

## 7. Discussion and conclusion

### 7.1 What improved and what did not

Compared with the baseline, D + T 0.50 reduced mean debris false positives on the test set by 44% (548 to 307) and improved debris precision, F1 and IoU in every seed. Macro F1 rose in two of the three seeds. Debris recall did not improve, Non-Pollutants precision fell, and most Natural Organic Material is still mistaken for debris. Focal loss and the Dice combination gave no overall benefit.

### 7.2 Separate contributions of mining and threshold

| Change in mean Marine Debris F1 | Validation | Test |
|---|---|---|
| Mining alone (baseline → D) | +0.043 | +0.017 |
| Threshold added to D (D → D + T 0.50) | +0.014 | +0.082 |
| Threshold alone (baseline → baseline + T 0.60) | −0.012 | not evaluated |

Neither component explains the result alone. On validation, mining gave most of the gain, and thresholding the baseline did not help. On test, most of the gain appeared when the threshold was added. A plausible reading is that mining makes debris and look-alikes easier to separate, which allows a moderate threshold to remove false positives at a smaller cost in recall. Because a thresholded baseline was not part of the frozen test protocol, the test data cannot show how much the threshold would have achieved without mining.

### 7.3 Limitations

- **Class imbalance.** Marine Debris has only 381 labelled test pixels, so a few dozen pixels change its scores noticeably.
- **Seed variability.** Three seeds show consistency but are too few for firm statistical conclusions.
- **Limited scene variety.** Pixels from one scene are similar, and validation has only 12 scenes, one with Waves. Validation could not reveal the Waves problem seen on test.
- **Sparse labels.** Metrics cover annotated pixels only and say nothing about the rest of each image.
- **Untuned choices.** The mining factor, focal exponent and Dice weight were each tried at one value, and only D was repeated over seeds. B and C might do better with other settings.
- **Patch-boundary errors.** They affect Algae in particular and were not corrected.
- **Test set use.** The test results have now been seen, so any further development should rely on validation data and state this.

### 7.4 Conclusion

The aim was to segment Marine Debris and Algae reliably. Algae was already classified well by the baseline and remained so, with F1 of about 0.97 on the test set. For Marine Debris, combining hard-negative mining with a fixed threshold of 0.50 produced the best U-Net configuration, raising test F1 from 0.524 ± 0.062 to 0.623 ± 0.026. About half of its debris predictions are still wrong, and the Random Forest remains more accurate, so the problem is reduced rather than solved.

## Reproducibility

All paths are relative to this folder.

| Content | Location |
|---|---|
| Baseline code, checkpoints and results | `MARIDA/` |
| Label reconstruction and data checks | `MARIDA/code/rebuild_labels.py`, `MARIDA/code/prepare_data.py` |
| Experiments A, D, C, B | `U_net_MARIDA_revised/<experiment>/` |
| Single-seed validation comparison | `U_net_MARIDA_revised/comparison/` |
| Seeds 1 and 2, three-seed validation summary | `U_net_MARIDA_revised/multi_seed/` |
| Final test evaluation and protocol | `U_net_MARIDA_revised/test_evaluation/` |

The run commands are in the README files of `MARIDA/`, `U_net_MARIDA_revised/` and `U_net_MARIDA_revised/multi_seed/`. Package versions are listed in `MARIDA/code/requirements.txt`.

## References

1. Kikaki K., Kakogeorgiou I., Mikeli P., Raitsos D. E., Karantzalos K. (2022). MARIDA: A benchmark for Marine Debris detection from Sentinel-2 remote sensing data. *PLoS ONE* 17(1): e0262247. https://doi.org/10.1371/journal.pone.0262247
2. Ronneberger O., Fischer P., Brox T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. https://arxiv.org/abs/1505.04597
3. Lin T.-Y., Goyal P., Girshick R., He K., Dollár P. (2017). Focal Loss for Dense Object Detection. https://arxiv.org/abs/1708.02002
