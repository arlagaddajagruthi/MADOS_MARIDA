# SHAP Analysis of the MariNeXt Model on MADOS

MariNeXt run 1 (`marinext_1.pth`), MADOS validation split, exact Shapley values over the 11 Sentinel-2 bands.
Prepared 4 December 2026.

## 1. Key findings at a glance

1. **The most influential input is B4 (red, 665 nm).** It accounts for 22% of all attribution (class-balanced mean |SHAP| = 2.46 logits, 95% CI 1.63–2.71). It is nearly twice as important as the next bands, the NIR pair B8 (1.26) and B8A (1.18). These are followed by green B3 (0.99) and the SWIR bands B11 (0.95) and B12 (0.89). The blue bands B2 (0.40) and the 60 m coastal band B1 (0.68) matter least. B4 is the top band in 25 of the 51 patch × class regions analysed.
2. **Each class relies on a physically meaningful band group.** Floating vegetation (Dense Sargassum, Sparse Floating Algae) depends on the red-edge and NIR bands (B5, B7, B8, B8A); Sediment-Laden Water, Sea snot, Foam and Jellyfish depend on high red reflectance (B4); Shallow and Turbid Water depend on green B3; Ships and Oil Platforms depend on SWIR (B11, B12), which also separates the two from each other; Marine Debris is supported by elevated NIR (B8, B7) and red, and is strongly opposed by high SWIR.
3. **Direction matters, and the model encodes known spectral physics.** Low red with high NIR/red-edge raises the Sargassum score; the vegetation red-edge appears as B4 opposing it (−1.67) and B8A supporting it (+4.30). High SWIR is the strongest evidence *against* Marine Debris.
4. **Band interactions are substantial.** Off-diagonal SHAP interaction values make up 49–68% of the total attribution magnitude, depending on the class. So MariNeXt reasons mainly from spectral *shape* (combinations and ratios of bands) rather than from single bands. The strongest pairs are B4 × B11, B6 × B8A and B4 × B5. Neighbouring red-edge/NIR bands are largely *redundant*: in Dense Sargassum, B5 × B7 has a strongly negative interaction (−3.59), meaning either band alone carries most of the information.
5. **The errors are explainable.** The most frequent confusions in the explained pixels are Waves & Wakes → Marine Water, Oil Spill → Marine Water, Ship ↔ Oil Platform, and Jellyfish → Ship. Contrastive SHAP shows which bands should have tipped each decision: for example, Oil Spill is distinguished from water mainly by B4, B2 and B11, but B3 and B5 pull towards water, and Ship and Oil Platform are separated almost entirely by B12 and B6.
6. **The explanations are faithful and exact.** Removing bands in SHAP order destroys the class score far faster than removing them at random (normalised area under the deletion curve: 0.04 vs 0.54, and 0.81 for the reverse order). Efficiency holds to within 4 × 10⁻⁶ logits for every pixel.

<!-- pagebreak -->

## 2. What was explained

### 2.1 Model

MariNeXt (`MariNeXt/marinext/marinext_wrapper.py`) is a SegNeXt-style semantic segmentation network with two parts:

- **Encoder:** an MSCAN encoder (`mscan.py`, config `marinext.tiny.240x240.mados.py`). It has four stages with 32/64/160/256 channels and depths 3/3/5/2, and uses multi-scale depth-wise strip-convolution attention (kernel sizes 5, 7, 11, 21).
- **Decoder:** a LightHamHead (`ham_head.py`). It concatenates the four stages at 1/4 resolution, then runs a "Hamburger" block: a matrix-decomposition step that factorises the features with non-negative matrix factorisation (NMF, rank 16, 7 iterations). A 1 × 1 classifier produces 15 class logits.

The logits (60 × 60 for a 240 × 240 patch) are upsampled bilinearly to full resolution, and a softmax gives class probabilities. This is exactly what `evaluation.py` does.

The analysis uses the **trained weights of run 1** (`trained_models/1/marinext_1.pth`, 4.25 M parameters). No layer was simplified or retrained.

### 2.2 Input features and preprocessing

The input is the 11 Sentinel-2 L2R (Rayleigh-corrected) reflectance bands, sorted by wavelength: B1 (442 nm), B2 (492), B3 (559), B4 (665), B5 (704), B6 (739), B7 (780), B8 (833), B8A (864), B11 (1610) and B12 (2186). Following `utils/dataset.py`:

1. The 20 m and 60 m bands are upsampled to 10 m by nearest-neighbour replication.
2. Missing values (NaN) are replaced with the band mean.
3. Each band is standardised as (x − mean) / std using the dataset band statistics.

These 11 bands are the features explained here.

### 2.3 Outputs explained

All of the following come from the same model evaluations:

- **Per-pixel class logit** (main target). Logits are additive, so SHAP values of class scores sum cleanly.
- **Per-pixel class probability** (softmax). This is more intuitive and reported in percentage points.
- **Region-level targets:** the mean logit and mean probability of class *c* over all pixels annotated as *c* in a patch. These explain *why the model recognises an object* rather than a single pixel.
- **Logit margins** between two classes (contrastive SHAP). Because SHAP is linear in the explained output, these are exact differences of per-class SHAP values.

<!-- pagebreak -->

## 3. Method

### 3.1 Choice of explainer

MariNeXt is a deep convolutional network, so **TreeSHAP does not apply**. Gradient-based explainers (DeepExplainer, GradientExplainer) rely on back-propagation rules that do not cover the iterative NMF step. They also give approximations whose error cannot be checked.

Because the feature set is small (M = 11 bands), the **exact Shapley value** can be computed by evaluating the real network on all 2¹¹ = 2,048 band coalitions per patch. This is the algorithm of `shap.ExactExplainer`. It gives:

- Shapley values with no sampling error, φᵢ = Σ_S |S|!(M−|S|−1)!/M! · [v(S ∪ {i}) − v(S)];
- exact pairwise Shapley interaction indices, from which the SHAP interaction values Φᵢⱼ (Lundberg et al., 2020) follow. Off-diagonal entries are Φᵢⱼ = Iᵢⱼ / 2; diagonal entries are main effects with Φᵢᵢ = φᵢ − Σⱼ Φᵢⱼ.

The `shap` package and PyTorch could not be installed in the computing environment (no package installs were possible). The MariNeXt forward pass was therefore re-implemented in NumPy, layer for layer, and the trained `.pth` weights were loaded with a torch-free reader (`SHAP_Analysis_Code/`). Section 5 shows that this port reproduces MariNeXt's behaviour.

### 3.2 Value function (what "removing a band" means)

For a coalition S, the bands outside S are set to their **dataset-mean reflectance** (0 after standardisation) over the whole patch. This is a *baseline* (interventional) Shapley value with the dataset mean as reference. It was chosen because it is exactly how MariNeXt's own pipeline treats a missing band: NaNs are imputed with the band mean. The reference output v(∅) is the model's prediction for a patch whose bands all sit at their mean. Waterfall plots start from this value (labelled "reference").

MariNeXt's Hamburger module draws **new random NMF bases on every forward pass**, even at test time. Shapley values are only defined for a deterministic function, so one fixed draw (seed 0) is shared by all coalitions and patches ("common random numbers"). Swapping in a different random draw changed only 1.8% of predicted labels (1,331 of 1,356 annotated test pixels unchanged), so this choice has little effect.

### 3.3 Sample selection

The SHAP analysis uses the **MADOS validation split** (642 patches, 36 scenes); the test set is kept untouched for evaluation. Patches were selected deterministically (`select_patches.py`) by greedy coverage:

- Each step adds the patch that most increases annotated-pixel coverage of under-represented classes. Each class targets min(600, total available) pixels.
- At most 2 patches come from any one Sentinel-2 scene, to keep the sample diverse.

The result is **26 patches from 16 scenes covering all 15 classes**. Within each patch, up to 300 annotated pixels per class were sampled at random (seeded) for pixel-level explanations, giving **6,048 explained pixels**. Full-resolution SHAP maps were kept for every pixel of every patch.

Annotated pixels per class: Marine Debris 353, Dense Sargassum 600, Sparse Floating Algae 278, Natural Organic Material 43, Ship 617, Oil Spill 344, Marine Water 708, Sediment-Laden Water 300, Foam 262, Turbid Water 300, Shallow Water 308, Waves & Wakes 540, Oil Platform 563, Jellyfish 532, Sea snot 300. The list of patches is in `selected_validation_patches.csv`.

Global statistics are **class-balanced**: the mean |SHAP| is computed per class and then averaged over classes, so water classes do not dominate. Confidence intervals come from a patch-level (cluster) bootstrap with 1,000 resamples.

### 3.4 Computational cost

The analysis required 26 × 2,048 = 53,248 full forward passes of MariNeXt, taking about 12 CPU-minutes per patch. Exact computation was affordable because only 11 features are involved, so no approximation was needed.

<!-- pagebreak -->

## 4. Results

### 4.1 Which input features are most influential overall? (Q1)

![Global band importance with 95% patch-bootstrap confidence intervals (left: logit space; right: probability space).](../Global_Feature_Importance/global_feature_importance_bar.png)

| Rank | Band | mean abs SHAP (logit) | 95% CI | share | rank in probability space |
|---|---|---|---|---|---|
| 1 | B4 (665 nm, red) | 2.46 | 1.63–2.71 | 22.5% | 1 |
| 2 | B8 (833 nm, NIR) | 1.26 | 0.98–1.40 | 11.6% | 6 |
| 3 | B8A (864 nm, narrow NIR) | 1.18 | 0.88–1.43 | 10.8% | 3 |
| 4 | B3 (559 nm, green) | 0.99 | 0.69–1.09 | 9.0% | 2 |
| 5 | B11 (1610 nm, SWIR-1) | 0.95 | 0.75–1.17 | 8.7% | 4 |
| 6 | B12 (2186 nm, SWIR-2) | 0.89 | 0.77–1.11 | 8.1% | 5 |
| 7 | B5 (704 nm, red-edge) | 0.86 | 0.60–0.99 | 7.9% | 7 |
| 8 | B7 (780 nm, red-edge) | 0.75 | 0.60–0.90 | 6.9% | 10 |
| 9 | B1 (442 nm, coastal, 60 m) | 0.68 | 0.51–0.82 | 6.2% | 9 |
| 10 | B6 (739 nm, red-edge) | 0.50 | 0.39–0.59 | 4.6% | 8 |
| 11 | B2 (492 nm, blue) | 0.40 | 0.31–0.49 | 3.7% | 11 |

B4 is clearly first; its confidence interval does not overlap with any other band's. The middle of the ranking (B8 … B5) is a group of six bands with overlapping intervals, so their exact order should not be over-interpreted. B2 and B6 are clearly the least used. The probability-space ranking agrees on the top band and the bottom band.

![Importance plotted against wavelength: two peaks, at the red band and in the NIR, with a secondary SWIR plateau.](../Global_Feature_Importance/spectral_importance_profile.png)

By native resolution, the four 10 m bands carry 47% of the attribution, the six 20 m bands 47% and the single 60 m band 6%. Per band, the 10 m bands are about 1.5 × as influential as the 20 m bands (1.28 vs 0.86).

![Rank of each band across 51 patch × class regions (exact region-level Shapley values). B4 has median rank 2 and is the top band in 25 of 51 regions.](../Global_Feature_Importance/band_rank_stability_boxplot.png)

### 4.2 Which features are important for each class? (Q2)

![Mean signed SHAP value of each band on the true-class logit. Red: the band pushes the pixel towards its correct class; blue: away from it.](../Class_Wise_Analysis/classwise_signed_shap_heatmap.png)

| Class | Bands that most support the class | Bands that oppose it |
|---|---|---|
| Marine Debris | B8 (+1.01), B4 (+0.97), B8A (+0.70), B7 (+0.62) | B11 (−0.42), B1 (−0.34) |
| Dense Sargassum | B8A (+4.30), B5 (+3.62), B8 (+2.81), B7 (+2.75) | B4 (−1.67), B1 (−1.00) |
| Sparse Floating Algae | B8A (+1.41), B7 (+1.22), B8 (+1.15), B5 (+1.12) | B12 (−0.49) |
| Natural Organic Material | B4 (+2.43), B8 (+1.80), B8A (+1.34) | B3 (−0.73) |
| Ship | B11 (+2.97), B4 (+2.49), B8A (+1.55), B8 (+1.45) | B7 (−0.86), B6 (−0.59) |
| Oil Spill | B2 (+1.03), B4 (+0.90), B11 (+0.66) | B3 (−0.81) |
| Marine Water | B3 (+0.40) | B4 (−0.59), B5 / B11 (−0.38) |
| Sediment-Laden Water | B4 (+7.92), B11 (+2.00), B5 (+1.25) | B3 (−1.10) |
| Foam | B4 (+3.24), B7 (+1.23), B3 (+1.05) | B1 (−1.26) |
| Turbid Water | B3 (+1.96), B12 (+1.62), B8 (+1.45) | B11 (−0.95) |
| Shallow Water | B3 (+3.22), B11 (+1.47) | B4 (−1.16), B8 (−0.59) |
| Waves & Wakes | B6 (+1.00), B1 (+0.64) | B11 (−0.74), B8A (−0.44) |
| Oil Platform | B12 (+3.98), B4 (+2.84), B8 (+2.04), B11 (+1.53) | B5 (−0.70), B7 (−0.64) |
| Jellyfish | B4 (+3.15), B8A (+2.19), B3 (+1.66), B1 (+1.39) | B12 (−1.89) |
| Sea snot | B4 (+7.22), B8 (+3.06), B8A (+2.21), B5 (+1.52) | B1 (−2.09), B3 (−1.31) |

![Relative importance of each band within each class (rows sum to 100%).](../Class_Wise_Analysis/classwise_importance_share_heatmap.png)

![Per-class signed contributions with 95% confidence intervals.](../Class_Wise_Analysis/classwise_signed_shap_small_multiples.png)

![Region-level exact SHAP of the mean class probability over each annotated object (percentage points). This explains object recognition rather than single pixels.](../Class_Wise_Analysis/region_level_probability_shap_heatmap.png)

### 4.3 How do the features influence predictions? (Q3)

In the beeswarm plots, each dot is one annotated pixel; its horizontal position is the band's SHAP value and its colour is the pixel's reflectance in that band.

![SHAP summary over all classes (class-balanced sample).](../Summary_Plots/beeswarm_all_classes_logit.png)

The main directional patterns are:

- **Red (B4):** high reflectance pushes strongly towards the "bright-water" and floating-matter classes (Sediment-Laden Water, Sea snot, Foam, Jellyfish). For floating vegetation the effect reverses: low B4 with high NIR is the red-edge signature of chlorophyll. For Marine Debris the B4 effect is *negatively* correlated with B4 reflectance (r = −0.63). Moderate red helps; very bright red (sediment, foam) argues for other classes.
- **NIR (B8, B8A, B7):** higher NIR reflectance increases the scores of the floating-material classes (Dense Sargassum, Sparse Floating Algae, Marine Debris, Sea snot). For Marine Debris, the SHAP value of B7 rises almost linearly with B7 reflectance (r = 0.84). This is the floating-matter NIR signal that water, a strong NIR absorber, lacks.
- **SWIR (B11, B12):** water absorbs SWIR almost completely, so a high SWIR signal indicates solid man-made objects. High B11/B12 strongly supports Ship (B11 SHAP vs reflectance r = 0.90) and Oil Platform. It is the strongest argument *against* Marine Debris: the pixels with the highest SWIR have debris SHAP values down to −3 logits.
- **Green (B3):** high B3 marks shallow and turbid water (B3 SHAP vs reflectance r = 0.84 for Shallow Water and 0.94 for Turbid Water), consistent with bottom reflectance and suspended-particle scattering.

![Marine Debris: high NIR (red dots, right) supports debris; high SWIR (red dots, far left on B11/B12) rules it out.](../Summary_Plots/beeswarm_class_Marine_Debris.png)

![Dependence plots for Dense Sargassum: SHAP value vs reflectance for the four most important bands. Colour shows the band with the strongest interaction.](../Dependence_Plots/dependence_class_Dense_Sargassum.png)

`Summary_Plots/` holds one beeswarm per class plus an overview grid. `Dependence_Plots/` holds the four-band dependence panels for every class, a pooled panel for all 11 bands, and `dependence_summary.csv`, which lists the reflectance–SHAP correlations.

<!-- pagebreak -->

### 4.4 Are there important feature interactions? (Q4)

Yes, and they are large.

![Left: mean |SHAP interaction value| for each band pair. Right: main effect vs total interaction per band.](../Feature_Interactions/global_interaction_heatmap.png)

- Off-diagonal interactions account for **49% (Sediment-Laden Water) to 68% (Oil Spill)** of the total |attribution| in each class. For every band, the summed interactions are as large as or larger than its main effect. B6 is the clearest case: little main effect but substantial interactions.
- The strongest global pairs are **B4 × B11** (red × SWIR, mean |Φᵢⱼ + Φⱼᵢ| = 1.07), **B6 × B8A** (red-edge × NIR, 0.88) and **B4 × B5** (red × red-edge, 0.80). These are the same contrasts that standard spectral indices use: red-edge position, and SWIR versus visible brightness.
- **Synergy (positive interactions):** the pair carries more information together than separately. Examples: B1 × B4 for Sea snot (+4.10), B4 × B11 for Natural Organic Material (+1.84), and B11 × B12 for Turbid Water (+2.13).
- **Redundancy (negative interactions):** neighbouring bands carry the same information, so removing both costs less than the sum of removing each. Examples: B5 × B7 for Dense Sargassum (−3.59), B4 × B11 for Sediment-Laden Water (−2.73), B8 × B8A for Foam (−1.50) and B11 × B12 for Ship (−1.48).

![Share of each class's attribution that comes from band interactions.](../Feature_Interactions/interaction_share_per_class.png)

![Signed pairwise interactions for the larger classes.](../Feature_Interactions/classwise_signed_interaction_heatmaps.png)

The top pairs per class are in `Feature_Interactions/top_interactions_per_class.csv`. Region-level exact Shapley interaction indices (`region_level_interaction_index_heatmap`) show the same leading pairs.

### 4.5 Why does the model make particular predictions? (Q5)

**Waterfall plots** start from the reference output (all bands at their mean) and add each band's SHAP value until they reach the model output f(x). **Force plots** show the same decomposition as pushing (red) and pulling (blue) arrows. Each class has a typical, correctly classified pixel (the median confidence among correct pixels).

![Typical correctly classified pixel of each class: the six largest band contributions.](../Individual_Predictions/waterfall_overview_all_classes.png)

**Example error: an Oil Spill pixel predicted as Marine Water** (Scene_112_13; the model is only 9% accurate on this patch). Red B4 (+1.26), blue B2 (+0.83) and SWIR B11 (+0.63) all support oil. However, green B3 (−0.98) pulls strongly away, and the Oil Spill logit ends at 0.46 against a Marine Water logit of 1.67 (P = 0.64). The spill is too spectrally faint here: its reflectance in every band is close to that of water.

![Why an Oil Spill pixel was classified as Marine Water.](../Individual_Predictions/waterfall_misclassified_Oil_Spill_as_Marine_Water.png)

**Contrastive SHAP** decomposes the logit margin between the true class and the class it was confused with:

- **Ship vs Oil Platform:** almost entirely decided by B12 and B6, which favour the platform. B3, B11, B5 and B2 favour the ship.
- **Waves & Wakes vs Marine Water:** B6, B1, B4 and B5 favour the wakes; NIR B8A and B8 favour water.
- **Jellyfish vs Ship:** B1 and B3 favour jellyfish; B12 favours ship.

![Contrastive SHAP for the six most frequent confusions.](../Class_Wise_Analysis/contrastive_shap_confused_pairs.png)

**Spatial SHAP maps** show each band's contribution at every pixel of a patch. Two patterns stand out. First, the contributions are spatially smooth and cover the whole patch, because MariNeXt's large attention kernels (up to 21 × 21 at 1/4 resolution) and the global NMF step let distant pixels influence each other. Second, some bands show border effects caused by zero-padding.

![Spatial SHAP maps for the Marine Debris logit (Scene_128_5).](../Individual_Predictions/spatial_shap_maps_Marine_Debris_Scene_128_5.png)

`Individual_Predictions/` also contains:

- decision plots for 60 pixels per class, separating correct from misclassified paths;
- region-level waterfalls of the mean class probability over each object;
- spatial maps for Oil Spill, Dense Sargassum, Sea snot, Jellyfish, Ship and Sediment-Laden Water;
- `selected_examples.csv`, which gives the coordinates and all values of every illustrated pixel.

### 4.6 What insights do we gain about the model's decision-making? (Q6)

1. **MariNeXt behaves like a spectral-index learner with spatial context.** Its strongest dependencies match established remote-sensing contrasts: the red-edge for floating vegetation (low B4 with high B5–B8A), the NIR excess of floating material over water, SWIR brightness for solid man-made objects, and green-band brightness for shallow and turbid water. This makes the model's decisions physically plausible and easier to defend in a paper.
2. **Red B4 is the backbone of the model.** Nearly every class uses it, either positively (bright water, foam, sea snot, ships) or negatively (vegetation). Corruption of B4, for example by sun glint or a saturated detector, would therefore have the widest impact on predictions.
3. **The 60 m B1 band and blue B2 add little on their own.** They act mostly through interactions (B1 × B4 for Sea snot). The model would probably lose little if B1 were degraded, which matters for a lighter-weight or band-subset version.
4. **Decisions depend on band combinations, not single thresholds.** With 50–68% of attribution in interactions, simple band-importance rankings should be read alongside the interaction figures. Neighbouring bands are partly redundant (B5/B7, B8/B8A, B11/B12), which also explains why many mid-ranked bands have overlapping confidence intervals.
5. **The weak classes are weak for spectral reasons.** Oil Spill and Waves & Wakes differ from Marine Water by small visible-band changes (contrastive SHAP margins below 2 logits), and Ship and Oil Platform share the SWIR-bright signature and are separated mainly by B12 and B6. Improving these classes will likely need more training data, more spatial context or extra inputs (for example SAR for oil) rather than different band choices.
6. **Context matters.** Pixel-level attributions spread across the patch, so MariNeXt's prediction for a pixel depends on the spectra of its neighbourhood, not only on the pixel itself.

<!-- pagebreak -->

## 5. Validation of the analysis

| Check | Result |
|---|---|
| NumPy port vs ground truth (120 random test patches, 63,746 annotated pixels, single model, no test-time augmentation) | overall accuracy 0.867, mIoU 0.463, mF1 0.568. Strong classes reproduce well: Sediment-Laden Water IoU 0.998, Turbid Water 0.924, Oil Spill 0.810, Marine Water 0.732, Oil Platform 0.690 |
| Accuracy of the SHAP sample (all annotated pixels, 26 validation patches) | between 9% (Scene_112_13, oil) and 100% per patch; 71.6% on the class-balanced 6,048-pixel sample |
| Efficiency: Σᵢ φᵢ = f(x) − f(reference) | max error 3.8 × 10⁻⁶ (logit), 1.8 × 10⁻⁷ (probability) |
| Interaction rows: Σⱼ Φᵢⱼ = φᵢ | max error 1.9 × 10⁻⁶ |
| Full-resolution SHAP maps vs pixel values | max difference 1.9 × 10⁻⁶ |
| Unit test on a function with known Shapley values and interactions | exact (error 10⁻¹⁵) |
| Deletion faithfulness (51 regions) | normalised area under curve: SHAP order 0.04, random 0.54, reverse order 0.81 |
| Sensitivity to the NMF random initialisation | 98.2% identical predictions |

![Confusion matrix of the NumPy port on 120 test patches.](model_port_validation_confusion_matrix.png)

![Deletion test: removing the bands with the largest SHAP values first collapses the class score; removing them last preserves it.](faithfulness_deletion_curves.png)

The port's accuracy is consistent with a correct implementation: a single incorrect layer would make predictions close to chance. The published MariNeXt results use a 5-run ensemble with test-time augmentation on the full test set, so they are not directly comparable to this single-run check on 120 patches.

## 6. Limitations

- **One trained run.** SHAP was computed for run 1 only. The other four runs can be explained with the same scripts by changing one path; the band rankings may differ in detail.
- **Rare classes.** Rare classes rest on few patches: Natural Organic Material has 43 pixels from 2 patches, and Sediment-Laden Water, Turbid Water and Sea snot each come from 1 patch. Their per-class findings should be treated as case studies; their confidence intervals cannot capture between-scene variability.
- **Baseline.** Replacing a band with its dataset mean over the whole patch moves inputs outside the training distribution when many bands are removed. This inflates interaction terms somewhat; it is the standard trade-off of baseline Shapley values. Results are relative to that reference.
- **Band-level features only.** Each band is treated as one feature over the whole patch, so the analysis explains *spectral* reliance. Spatial reliance is visible only through the SHAP maps, not as separate features.
- **No test-time augmentation or ensembling.** The explained model is the single network without the TTA and 5-model voting used in `evaluation.py`.
- **Sample-specific confusions.** The confusion counts come from the class-balanced explained sample, not from the whole validation set.

## 7. Folder guide

| Folder | Contents |
|---|---|
| `Global_Feature_Importance/` | global bar chart, spectral profile, rank-stability boxplot; CSVs with importance (with CI) and importance by resolution |
| `Class_Wise_Analysis/` | signed and share heatmaps, small multiples, region-level heatmap, contrastive SHAP; CSVs for each |
| `Summary_Plots/` | beeswarm for all classes (logit and probability), one per class, overview grid |
| `Dependence_Plots/` | dependence panels for each class, pooled dependence for all bands, `dependence_summary.csv` |
| `Individual_Predictions/` | waterfall, force and decision plots, spatial SHAP maps, region waterfalls, `selected_examples.csv` |
| `Feature_Interactions/` | interaction heatmaps, interaction share per class, interaction dependence, region-level interaction index; CSVs |
| `Results_and_Reports/` | this report (MD/PDF), `shap_values_pixels_true_class.csv`, `shap_values_all_classes.npz` (all classes, interactions, base and output values), `region_level_exact_shap_per_patch_class.csv` (in Class_Wise_Analysis), validation tables, selected patches, `analysis_summary.json` |
| `SHAP_Analysis_Code/` | all scripts, with a README describing how to reproduce the analysis |

All figures are saved as 300-dpi PNG.

**References.** Kikaki, K., Kakogeorgiou, I., Hoteit, I., Karantzalos, K. (2024). Detecting marine pollutants and sea surface features with deep learning in Sentinel-2 imagery. *ISPRS J. Photogramm. Remote Sens.* 210, 39–54. Lundberg, S. M., Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*. Lundberg, S. M. et al. (2020). From local explanations to global understanding with explainable AI for trees. *Nat. Mach. Intell.* 2, 56–67 (SHAP interaction values). Guo, M.-H. et al. (2022). SegNeXt. *NeurIPS*. Geng, Z. et al. (2021). Is attention better than matrix decomposition? *ICLR*.
