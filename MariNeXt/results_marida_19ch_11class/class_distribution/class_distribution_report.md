# MariNeXt 19ch on MARIDA, 11 classes: class mapping and distribution

Validation: every original class is mapped exactly once, every class has at least one source class, and per-class pixel counts are preserved by the mapping.

## Mapping

| original_id | original_name | target_id | target_name | use |
|---|---|---|---|---|
| 1 | Marine Debris | 1 | Marine Debris | train + evaluate |
| 2 | Dense Sargassum | 2 | Dense Sargassum | train + evaluate |
| 3 | Sparse Sargassum | 3 | Sparse Sargassum | train + evaluate |
| 4 | Natural Organic Material | 4 | Natural Organic Material | train + evaluate |
| 5 | Ship | 5 | Ship | train + evaluate |
| 6 | Clouds | 6 | Clouds | train + evaluate |
| 7 | Marine Water | 7 | Marine Water | train + evaluate |
| 8 | Sediment-Laden Water | 8 | Sediment-Laden Water | train + evaluate |
| 9 | Foam | 9 | Foam | train + evaluate |
| 10 | Turbid Water | 10 | Turbid Water | train + evaluate |
| 11 | Shallow Water | 11 | Shallow Water | train + evaluate |
| 12 | Waves | 7 | Marine Water | train + evaluate |
| 13 | Cloud Shadows | 7 | Marine Water | train + evaluate |
| 14 | Wakes | 7 | Marine Water | train + evaluate |
| 15 | Mixed Water | 7 | Marine Water | train + evaluate |

## Original class pixel counts (labelled pixels)

| original_id | original_name | target_id | target_name | train | val | test | total |
|---|---|---|---|---|---|---|---|
| 1 | Marine Debris | 1 | Marine Debris | 1,943 | 1,075 | 381 | 3,399 |
| 2 | Dense Sargassum | 2 | Dense Sargassum | 870 | 1,167 | 760 | 2,797 |
| 3 | Sparse Sargassum | 3 | Sparse Sargassum | 1,091 | 385 | 881 | 2,357 |
| 4 | Natural Organic Material | 4 | Natural Organic Material | 723 | 92 | 49 | 864 |
| 5 | Ship | 5 | Ship | 3,289 | 1,340 | 1,174 | 5,803 |
| 6 | Clouds | 6 | Clouds | 65,295 | 19,262 | 32,843 | 117,400 |
| 7 | Marine Water | 7 | Marine Water | 86,877 | 18,839 | 23,443 | 129,159 |
| 8 | Sediment-Laden Water | 8 | Sediment-Laden Water | 154,335 | 125,565 | 93,037 | 372,937 |
| 9 | Foam | 9 | Foam | 469 | 369 | 387 | 1,225 |
| 10 | Turbid Water | 10 | Turbid Water | 86,820 | 38,566 | 32,226 | 157,612 |
| 11 | Shallow Water | 11 | Shallow Water | 13,852 | 1,011 | 2,506 | 17,369 |
| 12 | Waves | 7 | Marine Water | 2,975 | 987 | 1,865 | 5,827 |
| 13 | Cloud Shadows | 7 | Marine Water | 5,675 | 2,404 | 3,649 | 11,728 |
| 14 | Wakes | 7 | Marine Water | 4,974 | 1,946 | 1,570 | 8,490 |
| 15 | Mixed Water | 7 | Marine Water | 224 | 94 | 92 | 410 |

## Class pixel counts used for training / evaluation

| target_id | target_name | original_classes | train | train_% | val | val_% | test | test_% | total |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Marine Debris | Marine Debris | 1,943 | 0.452 | 1,075 | 0.504 | 381 | 0.196 | 3,399 |
| 2 | Dense Sargassum | Dense Sargassum | 870 | 0.203 | 1,167 | 0.548 | 760 | 0.39 | 2,797 |
| 3 | Sparse Sargassum | Sparse Sargassum | 1,091 | 0.254 | 385 | 0.181 | 881 | 0.452 | 2,357 |
| 4 | Natural Organic Material | Natural Organic Material | 723 | 0.168 | 92 | 0.043 | 49 | 0.025 | 864 |
| 5 | Ship | Ship | 3,289 | 0.766 | 1,340 | 0.629 | 1,174 | 0.602 | 5,803 |
| 6 | Clouds | Clouds | 65,295 | 15.206 | 19,262 | 9.039 | 32,843 | 16.854 | 117,400 |
| 7 | Marine Water | Marine Water, Waves, Cloud Shadows, Wakes, Mixed Water | 100,725 | 23.456 | 24,270 | 11.389 | 30,619 | 15.713 | 155,614 |
| 8 | Sediment-Laden Water | Sediment-Laden Water | 154,335 | 35.941 | 125,565 | 58.922 | 93,037 | 47.745 | 372,937 |
| 9 | Foam | Foam | 469 | 0.109 | 369 | 0.173 | 387 | 0.199 | 1,225 |
| 10 | Turbid Water | Turbid Water | 86,820 | 20.218 | 38,566 | 18.097 | 32,226 | 16.538 | 157,612 |
| 11 | Shallow Water | Shallow Water | 13,852 | 3.226 | 1,011 | 0.474 | 2,506 | 1.286 | 17,369 |

## Loss weights (MariNeXt rule 1 / ln(1.03 + p), p from the training split)

| class | abbr | train_pixel_distribution_p | loss_weight_1/ln(1.03+p) |
|---|---|---|---|
| Marine Debris | MD | 0.004524792078882456 | 29.46186443900901 |
| Dense Sargassum | DenS | 0.0020260263700038195 | 31.721977330995973 |
| Sparse Sargassum | SpS | 0.0025406836066395044 | 31.22809340891463 |
| Natural Organic Material | NatM | 0.0016836976865306497 | 32.059373353616415 |
| Ship | Ship | 0.007659310940653086 | 27.050777574214717 |
| Clouds | Clouds | 0.1520567685365677 | 5.978860708739417 |
| Marine Water | MWater | 0.23456494510173798 | 4.260247510017994 |
| Sediment-Laden Water | SLWater | 0.3594100773334503 | 3.0406296326818225 |
| Foam | Foam | 0.0010921912034973502 | 32.659864879325696 |
| Turbid Water | TWater | 0.20218345522880554 | 4.7895527404078 |
| Shallow Water | SWater | 0.032258063554763794 | 16.55714364554551 |

## Per split

- **train**: {'patches': 694, 'labelled_pixels': 429412, 'ignored_pixels (mapped to 0)': 0, 'unlabelled_pixels (0 in _cl)': 45052572, 'pixels_used': 429412, 'nan_values_per_band (imputed with the band mean)': [0, 0, 0, 0, 0, 0, 0, 0, 0, 260, 356], 'original_classes_absent': [], 'classes_absent': []}
- **val**: {'patches': 328, 'labelled_pixels': 213102, 'ignored_pixels (mapped to 0)': 0, 'unlabelled_pixels (0 in _cl)': 21282706, 'pixels_used': 213102, 'nan_values_per_band (imputed with the band mean)': [69710, 65929, 67551, 69067, 69572, 70024, 70604, 66571, 71188, 73052, 74516], 'original_classes_absent': [], 'classes_absent': []}
- **test**: {'patches': 359, 'labelled_pixels': 194863, 'ignored_pixels (mapped to 0)': 0, 'unlabelled_pixels (0 in _cl)': 23332561, 'pixels_used': 194863, 'nan_values_per_band (imputed with the band mean)': [18738, 16291, 17320, 18345, 19056, 19540, 19780, 16850, 20040, 22112, 22996], 'original_classes_absent': [], 'classes_absent': []}
