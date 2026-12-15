# MariNeXt 19ch on MARIDA, 5 consolidated classes: class mapping and distribution

Validation: every original class is mapped exactly once, every class has at least one source class, and per-class pixel counts are preserved by the mapping.

## Mapping

| original_id | original_name | target_id | target_name | use |
|---|---|---|---|---|
| 1 | Marine Debris | 1 | Marine Debris | train + evaluate |
| 2 | Dense Sargassum | 2 | Algae | train + evaluate |
| 3 | Sparse Sargassum | 2 | Algae | train + evaluate |
| 4 | Natural Organic Material | 5 | Non-Pollutants | train + evaluate |
| 5 | Ship | 5 | Non-Pollutants | train + evaluate |
| 6 | Clouds | 0 | Ignored | excluded (ignored) |
| 7 | Marine Water | 3 | Water | train + evaluate |
| 8 | Sediment-Laden Water | 4 | Sediment-Laden Water | train + evaluate |
| 9 | Foam | 3 | Water | train + evaluate |
| 10 | Turbid Water | 3 | Water | train + evaluate |
| 11 | Shallow Water | 3 | Water | train + evaluate |
| 12 | Waves | 3 | Water | train + evaluate |
| 13 | Cloud Shadows | 3 | Water | train + evaluate |
| 14 | Wakes | 3 | Water | train + evaluate |
| 15 | Mixed Water | 3 | Water | train + evaluate |

## Original class pixel counts (labelled pixels)

| original_id | original_name | target_id | target_name | train | val | test | total |
|---|---|---|---|---|---|---|---|
| 1 | Marine Debris | 1 | Marine Debris | 1,943 | 1,075 | 381 | 3,399 |
| 2 | Dense Sargassum | 2 | Algae | 870 | 1,167 | 760 | 2,797 |
| 3 | Sparse Sargassum | 2 | Algae | 1,091 | 385 | 881 | 2,357 |
| 4 | Natural Organic Material | 5 | Non-Pollutants | 723 | 92 | 49 | 864 |
| 5 | Ship | 5 | Non-Pollutants | 3,289 | 1,340 | 1,174 | 5,803 |
| 6 | Clouds | 0 | Ignored | 65,295 | 19,262 | 32,843 | 117,400 |
| 7 | Marine Water | 3 | Water | 86,877 | 18,839 | 23,443 | 129,159 |
| 8 | Sediment-Laden Water | 4 | Sediment-Laden Water | 154,335 | 125,565 | 93,037 | 372,937 |
| 9 | Foam | 3 | Water | 469 | 369 | 387 | 1,225 |
| 10 | Turbid Water | 3 | Water | 86,820 | 38,566 | 32,226 | 157,612 |
| 11 | Shallow Water | 3 | Water | 13,852 | 1,011 | 2,506 | 17,369 |
| 12 | Waves | 3 | Water | 2,975 | 987 | 1,865 | 5,827 |
| 13 | Cloud Shadows | 3 | Water | 5,675 | 2,404 | 3,649 | 11,728 |
| 14 | Wakes | 3 | Water | 4,974 | 1,946 | 1,570 | 8,490 |
| 15 | Mixed Water | 3 | Water | 224 | 94 | 92 | 410 |

## Class pixel counts used for training / evaluation

| target_id | target_name | original_classes | train | train_% | val | val_% | test | test_% | total |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Marine Debris | Marine Debris | 1,943 | 0.534 | 1,075 | 0.555 | 381 | 0.235 | 3,399 |
| 2 | Algae | Dense Sargassum, Sparse Sargassum | 1,961 | 0.539 | 1,552 | 0.801 | 1,641 | 1.013 | 5,154 |
| 3 | Water | Marine Water, Foam, Turbid Water, Shallow Water, Waves, Cloud Shadows, Wakes, Mixed Water | 201,866 | 55.44 | 64,216 | 33.128 | 65,738 | 40.574 | 331,820 |
| 4 | Sediment-Laden Water | Sediment-Laden Water | 154,335 | 42.386 | 125,565 | 64.778 | 93,037 | 57.423 | 372,937 |
| 5 | Non-Pollutants | Natural Organic Material, Ship | 4,012 | 1.102 | 1,432 | 0.739 | 1,223 | 0.755 | 6,667 |

## Loss weights (MariNeXt rule 1 / ln(1.03 + p), p from the training split)

| class | abbr | train_pixel_distribution_p | loss_weight_1/ln(1.03+p) |
|---|---|---|---|
| Marine Debris | MD | 0.005336197093129158 | 28.79669932392072 |
| Algae | Algae | 0.005385631695389748 | 28.757160114118346 |
| Water | Water | 0.5543987154960632 | 2.1729447790682612 |
| Sediment-Laden Water | SLWater | 0.42386099696159363 | 2.672205085323801 |
| Non-Pollutants | NonPoll | 0.011018436402082443 | 24.87593144330563 |

## Per split

- **train**: {'patches': 694, 'labelled_pixels': 429412, 'ignored_pixels (mapped to 0)': 65295, 'unlabelled_pixels (0 in _cl)': 45052572, 'pixels_used': 364117, 'nan_values_per_band (imputed with the band mean)': [0, 0, 0, 0, 0, 0, 0, 0, 0, 260, 356], 'original_classes_absent': [], 'classes_absent': []}
- **val**: {'patches': 328, 'labelled_pixels': 213102, 'ignored_pixels (mapped to 0)': 19262, 'unlabelled_pixels (0 in _cl)': 21282706, 'pixels_used': 193840, 'nan_values_per_band (imputed with the band mean)': [69710, 65929, 67551, 69067, 69572, 70024, 70604, 66571, 71188, 73052, 74516], 'original_classes_absent': [], 'classes_absent': []}
- **test**: {'patches': 359, 'labelled_pixels': 194863, 'ignored_pixels (mapped to 0)': 32843, 'unlabelled_pixels (0 in _cl)': 23332561, 'pixels_used': 162020, 'nan_values_per_band (imputed with the band mean)': [18738, 16291, 17320, 18345, 19056, 19540, 19780, 16850, 20040, 22112, 22996], 'original_classes_absent': [], 'classes_absent': []}
