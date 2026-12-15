# MADOS: original -> consolidated class mapping and distribution (MariNeXt, 11 bands)

Validation: every original class is mapped exactly once, every consolidated class has at least one source class, and per-class pixel counts are preserved by the mapping.

## Mapping

| original_id | original_name | consolidated_id | consolidated_name | use |
|---|---|---|---|---|
| 1 | Marine Debris | 1 | Marine Debris | train + evaluate |
| 2 | Dense Sargassum | 3 | Algae | train + evaluate |
| 3 | Sparse Floating Algae | 3 | Algae | train + evaluate |
| 4 | Natural Organic Material | 6 | Non-Pollutants | train + evaluate |
| 5 | Ship | 6 | Non-Pollutants | train + evaluate |
| 6 | Oil Spill | 2 | Oil Spill | train + evaluate |
| 7 | Marine Water | 4 | Water | train + evaluate |
| 8 | Sediment-Laden Water | 5 | Sediment-Laden Water | train + evaluate |
| 9 | Foam | 4 | Water | train + evaluate |
| 10 | Turbid Water | 4 | Water | train + evaluate |
| 11 | Shallow Water | 4 | Water | train + evaluate |
| 12 | Waves & Wakes | 4 | Water | train + evaluate |
| 13 | Oil Platform | 6 | Non-Pollutants | train + evaluate |
| 14 | Jellyfish | 6 | Non-Pollutants | train + evaluate |
| 15 | Sea snot | 6 | Non-Pollutants | train + evaluate |

## Original class pixel counts (labelled pixels)

| original_id | original_name | consolidated_id | consolidated_name | train | val | test | total |
|---|---|---|---|---|---|---|---|
| 1 | Marine Debris | 1 | Marine Debris | 2,561 | 1,162 | 973 | 4,696 |
| 2 | Dense Sargassum | 3 | Algae | 1,838 | 1,167 | 1,303 | 4,308 |
| 3 | Sparse Floating Algae | 3 | Algae | 2,559 | 627 | 1,786 | 4,972 |
| 4 | Natural Organic Material | 6 | Non-Pollutants | 1,081 | 95 | 278 | 1,454 |
| 5 | Ship | 6 | Non-Pollutants | 5,908 | 3,740 | 3,574 | 13,222 |
| 6 | Oil Spill | 2 | Oil Spill | 140,584 | 42,456 | 51,528 | 234,568 |
| 7 | Marine Water | 4 | Water | 264,943 | 92,294 | 139,465 | 496,702 |
| 8 | Sediment-Laden Water | 5 | Sediment-Laden Water | 157,242 | 125,565 | 93,254 | 376,061 |
| 9 | Foam | 4 | Water | 469 | 369 | 387 | 1,225 |
| 10 | Turbid Water | 4 | Water | 89,062 | 39,076 | 42,168 | 170,306 |
| 11 | Shallow Water | 4 | Water | 70,002 | 40,019 | 12,732 | 122,753 |
| 12 | Waves & Wakes | 4 | Water | 9,975 | 3,998 | 6,401 | 20,374 |
| 13 | Oil Platform | 6 | Non-Pollutants | 6,988 | 3,923 | 4,790 | 15,701 |
| 14 | Jellyfish | 6 | Non-Pollutants | 1,339 | 928 | 274 | 2,541 |
| 15 | Sea snot | 6 | Non-Pollutants | 7,336 | 2,702 | 2,234 | 12,272 |

## Consolidated class pixel counts

| consolidated_id | consolidated_name | original_classes | train | train_%_of_used | val | val_%_of_used | test | test_%_of_used | total |
|---|---|---|---|---|---|---|---|---|---|
| 0 | Ignored |  | 0 |  | 0 |  | 0 |  | 0 |
| 1 | Marine Debris | Marine Debris | 2,561 | 0.336 | 1,162 | 0.324 | 973 | 0.269 | 4,696 |
| 2 | Oil Spill | Oil Spill | 140,584 | 18.452 | 42,456 | 11.855 | 51,528 | 14.268 | 234,568 |
| 3 | Algae | Dense Sargassum, Sparse Floating Algae | 4,397 | 0.577 | 1,794 | 0.501 | 3,089 | 0.855 | 9,280 |
| 4 | Water | Marine Water, Foam, Turbid Water, Shallow Water, Waves & Wakes | 434,451 | 57.023 | 175,756 | 49.077 | 201,153 | 55.698 | 811,360 |
| 5 | Sediment-Laden Water | Sediment-Laden Water | 157,242 | 20.638 | 125,565 | 35.062 | 93,254 | 25.822 | 376,061 |
| 6 | Non-Pollutants | Natural Organic Material, Ship, Oil Platform, Jellyfish, Sea snot | 22,652 | 2.973 | 11,388 | 3.18 | 11,150 | 3.087 | 45,190 |

## Loss weights (original MariNeXt rule, distribution summed over merged classes)

| class | abbr | pixel_distribution_p | loss_weight_1/ln(1.03+p) |
|---|---|---|---|
| Marine Debris | MD | 0.0033599999733269215 | 30.473284621956 |
| Oil Spill | Oil | 0.18452000617980957 | 5.145384323787391 |
| Algae | Algae | 0.005769999697804451 | 28.45345957187565 |
| Water | Water | 0.5702400207519531 | 2.126964324294853 |
| Sediment-Laden Water | SLWater | 0.2063799947500229 | 4.712807387514144 |
| Non-Pollutants | NonPoll | 0.029729999601840973 | 17.237171561856037 |

## Ignored / excluded pixels

- **train**: {'patches': 1433, 'labelled_pixels': 761887, 'ignored_pixels (mapped to 0)': 0, 'unlabelled_pixels (class 0 in _cl)': 81778913, 'pixels_used': 761887, 'original_classes_absent': [], 'consolidated_classes_absent': []}
- **val**: {'patches': 642, 'labelled_pixels': 358121, 'ignored_pixels (mapped to 0)': 0, 'unlabelled_pixels (class 0 in _cl)': 36621079, 'pixels_used': 358121, 'original_classes_absent': [], 'consolidated_classes_absent': []}
- **test**: {'patches': 728, 'labelled_pixels': 361147, 'ignored_pixels (mapped to 0)': 0, 'unlabelled_pixels (class 0 in _cl)': 41571653, 'pixels_used': 361147, 'original_classes_absent': [], 'consolidated_classes_absent': []}
