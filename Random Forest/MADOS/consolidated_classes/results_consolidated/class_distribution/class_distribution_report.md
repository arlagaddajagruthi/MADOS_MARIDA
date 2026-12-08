# MADOS: original -> consolidated class mapping and distribution

Validation: every original class is mapped exactly once, every consolidated class has at least one source class, and per-class pixel counts are preserved by the mapping.

## Mapping

|   original_id | original_name            |   consolidated_id | consolidated_name    | use              |
|--------------:|:-------------------------|------------------:|:---------------------|:-----------------|
|             1 | Marine Debris            |                 1 | Marine Debris        | train + evaluate |
|             2 | Dense Sargassum          |                 3 | Algae                | train + evaluate |
|             3 | Sparse Floating Algae    |                 3 | Algae                | train + evaluate |
|             4 | Natural Organic Material |                 6 | Non-Pollutants       | train + evaluate |
|             5 | Ship                     |                 6 | Non-Pollutants       | train + evaluate |
|             6 | Oil Spill                |                 2 | Oil Spill            | train + evaluate |
|             7 | Marine Water             |                 4 | Water                | train + evaluate |
|             8 | Sediment-Laden Water     |                 5 | Sediment-Laden Water | train + evaluate |
|             9 | Foam                     |                 4 | Water                | train + evaluate |
|            10 | Turbid Water             |                 4 | Water                | train + evaluate |
|            11 | Shallow Water            |                 4 | Water                | train + evaluate |
|            12 | Waves & Wakes            |                 4 | Water                | train + evaluate |
|            13 | Oil Platform             |                 6 | Non-Pollutants       | train + evaluate |
|            14 | Jellyfish                |                 6 | Non-Pollutants       | train + evaluate |
|            15 | Sea snot                 |                 6 | Non-Pollutants       | train + evaluate |

## Original class pixel counts (labelled pixels)

|   original_id | original_name            |   consolidated_id | consolidated_name    |   train |    val |   test |   total |
|--------------:|:-------------------------|------------------:|:---------------------|--------:|-------:|-------:|--------:|
|             1 | Marine Debris            |                 1 | Marine Debris        |    2561 |   1162 |    973 |    4696 |
|             2 | Dense Sargassum          |                 3 | Algae                |    1838 |   1167 |   1303 |    4308 |
|             3 | Sparse Floating Algae    |                 3 | Algae                |    2559 |    627 |   1786 |    4972 |
|             4 | Natural Organic Material |                 6 | Non-Pollutants       |    1081 |     95 |    278 |    1454 |
|             5 | Ship                     |                 6 | Non-Pollutants       |    5908 |   3740 |   3574 |   13222 |
|             6 | Oil Spill                |                 2 | Oil Spill            |  140584 |  42456 |  51528 |  234568 |
|             7 | Marine Water             |                 4 | Water                |  264773 |  92294 | 139465 |  496532 |
|             8 | Sediment-Laden Water     |                 5 | Sediment-Laden Water |  157242 | 125565 |  93254 |  376061 |
|             9 | Foam                     |                 4 | Water                |     469 |    369 |    387 |    1225 |
|            10 | Turbid Water             |                 4 | Water                |   89062 |  39076 |  42168 |  170306 |
|            11 | Shallow Water            |                 4 | Water                |   70002 |  40019 |  12732 |  122753 |
|            12 | Waves & Wakes            |                 4 | Water                |    9975 |   3998 |   6401 |   20374 |
|            13 | Oil Platform             |                 6 | Non-Pollutants       |    6988 |   3923 |   4790 |   15701 |
|            14 | Jellyfish                |                 6 | Non-Pollutants       |    1339 |    928 |    274 |    2541 |
|            15 | Sea snot                 |                 6 | Non-Pollutants       |    7336 |   2702 |   2234 |   12272 |

## Consolidated class pixel counts

|   consolidated_id | consolidated_name    | original_classes                                                  |   train |   train_%_of_used |    val |   val_%_of_used |   test |   test_%_of_used |   total |
|------------------:|:---------------------|:------------------------------------------------------------------|--------:|------------------:|-------:|----------------:|-------:|-----------------:|--------:|
|                 0 | Ignored              |                                                                   |       0 |           nan     |      0 |         nan     |      0 |          nan     |       0 |
|                 1 | Marine Debris        | Marine Debris                                                     |    2561 |             0.336 |   1162 |           0.324 |    973 |            0.269 |    4696 |
|                 2 | Oil Spill            | Oil Spill                                                         |  140584 |            18.456 |  42456 |          11.855 |  51528 |           14.268 |  234568 |
|                 3 | Algae                | Dense Sargassum, Sparse Floating Algae                            |    4397 |             0.577 |   1794 |           0.501 |   3089 |            0.855 |    9280 |
|                 4 | Water                | Marine Water, Foam, Turbid Water, Shallow Water, Waves & Wakes    |  434281 |            57.013 | 175756 |          49.077 | 201153 |           55.698 |  811190 |
|                 5 | Sediment-Laden Water | Sediment-Laden Water                                              |  157242 |            20.643 | 125565 |          35.062 |  93254 |           25.822 |  376061 |
|                 6 | Non-Pollutants       | Natural Organic Material, Ship, Oil Platform, Jellyfish, Sea snot |   22652 |             2.974 |  11388 |           3.18  |  11150 |            3.087 |   45190 |

## Ignored / excluded pixels

- **train**: {'labelled_pixels': 761717, 'ignored_pixels (mapped to 0)': 0, 'unlabelled_pixels (class 0 in _cl)': 81721483, 'pixels_used': 761717, 'original_classes_absent': [], 'consolidated_classes_absent': []}
- **val**: {'labelled_pixels': 358121, 'ignored_pixels (mapped to 0)': 0, 'unlabelled_pixels (class 0 in _cl)': 36621079, 'pixels_used': 358121, 'original_classes_absent': [], 'consolidated_classes_absent': []}
- **test**: {'labelled_pixels': 361147, 'ignored_pixels (mapped to 0)': 0, 'unlabelled_pixels (class 0 in _cl)': 41571653, 'pixels_used': 361147, 'original_classes_absent': [], 'consolidated_classes_absent': []}
