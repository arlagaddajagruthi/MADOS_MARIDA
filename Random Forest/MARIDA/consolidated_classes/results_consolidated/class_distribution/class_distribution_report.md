# MARIDA: original -> consolidated class mapping and distribution

Validation: every original class is mapped exactly once, every consolidated class has at least one source class, and per-class pixel counts are preserved by the mapping.

## Mapping

|   original_id | original_name            |   consolidated_id | consolidated_name    | use                |
|--------------:|:-------------------------|------------------:|:---------------------|:-------------------|
|             1 | Marine Debris            |                 1 | Marine Debris        | train + evaluate   |
|             2 | Dense Sargassum          |                 2 | Algae                | train + evaluate   |
|             3 | Sparse Sargassum         |                 2 | Algae                | train + evaluate   |
|             4 | Natural Organic Material |                 5 | Non-Pollutants       | train + evaluate   |
|             5 | Ship                     |                 5 | Non-Pollutants       | train + evaluate   |
|             6 | Clouds                   |                 0 | Ignored              | excluded (ignored) |
|             7 | Marine Water             |                 3 | Water                | train + evaluate   |
|             8 | Sediment-Laden Water     |                 4 | Sediment-Laden Water | train + evaluate   |
|             9 | Foam                     |                 3 | Water                | train + evaluate   |
|            10 | Turbid Water             |                 3 | Water                | train + evaluate   |
|            11 | Shallow Water            |                 3 | Water                | train + evaluate   |
|            12 | Waves                    |                 3 | Water                | train + evaluate   |
|            13 | Cloud Shadows            |                 3 | Water                | train + evaluate   |
|            14 | Wakes                    |                 3 | Water                | train + evaluate   |
|            15 | Mixed Water              |                 3 | Water                | train + evaluate   |

## Original class pixel counts (labelled pixels)

|   original_id | original_name            |   consolidated_id | consolidated_name    |   train |    val |   test |   total |
|--------------:|:-------------------------|------------------:|:---------------------|--------:|-------:|-------:|--------:|
|             1 | Marine Debris            |                 1 | Marine Debris        |    1943 |   1075 |    381 |    3399 |
|             2 | Dense Sargassum          |                 2 | Algae                |     870 |   1167 |    760 |    2797 |
|             3 | Sparse Sargassum         |                 2 | Algae                |    1091 |    385 |    881 |    2357 |
|             4 | Natural Organic Material |                 5 | Non-Pollutants       |     723 |     92 |     49 |     864 |
|             5 | Ship                     |                 5 | Non-Pollutants       |    3289 |   1340 |   1174 |    5803 |
|             6 | Clouds                   |                 0 | Ignored              |   65295 |  19262 |  32843 |  117400 |
|             7 | Marine Water             |                 3 | Water                |   86877 |  18839 |  23443 |  129159 |
|             8 | Sediment-Laden Water     |                 4 | Sediment-Laden Water |  154335 | 125565 |  93037 |  372937 |
|             9 | Foam                     |                 3 | Water                |     469 |    369 |    387 |    1225 |
|            10 | Turbid Water             |                 3 | Water                |   86820 |  38566 |  32226 |  157612 |
|            11 | Shallow Water            |                 3 | Water                |   13852 |   1011 |   2506 |   17369 |
|            12 | Waves                    |                 3 | Water                |    2975 |    987 |   1865 |    5827 |
|            13 | Cloud Shadows            |                 3 | Water                |    5675 |   2404 |   3649 |   11728 |
|            14 | Wakes                    |                 3 | Water                |    4974 |   1946 |   1570 |    8490 |
|            15 | Mixed Water              |                 3 | Water                |     224 |     94 |     92 |     410 |

## Consolidated class pixel counts

|   consolidated_id | consolidated_name    | original_classes                                                                          |   train |   train_%_of_used |    val |   val_%_of_used |   test |   test_%_of_used |   total |
|------------------:|:---------------------|:------------------------------------------------------------------------------------------|--------:|------------------:|-------:|----------------:|-------:|-----------------:|--------:|
|                 0 | Ignored              | Clouds                                                                                    |   65295 |           nan     |  19262 |         nan     |  32843 |          nan     |  117400 |
|                 1 | Marine Debris        | Marine Debris                                                                             |    1943 |             0.534 |   1075 |           0.555 |    381 |            0.235 |    3399 |
|                 2 | Algae                | Dense Sargassum, Sparse Sargassum                                                         |    1961 |             0.539 |   1552 |           0.801 |   1641 |            1.013 |    5154 |
|                 3 | Water                | Marine Water, Foam, Turbid Water, Shallow Water, Waves, Cloud Shadows, Wakes, Mixed Water |  201866 |            55.44  |  64216 |          33.128 |  65738 |           40.574 |  331820 |
|                 4 | Sediment-Laden Water | Sediment-Laden Water                                                                      |  154335 |            42.386 | 125565 |          64.778 |  93037 |           57.423 |  372937 |
|                 5 | Non-Pollutants       | Natural Organic Material, Ship                                                            |    4012 |             1.102 |   1432 |           0.739 |   1223 |            0.755 |    6667 |

## Ignored / excluded pixels

- **train**: {'labelled_pixels': 429412, 'ignored_pixels (mapped to 0)': 65295, 'unlabelled_pixels (class 0 in _cl)': 45052572, 'pixels_used': 364117, 'original_classes_absent': [], 'consolidated_classes_absent': []}
- **val**: {'labelled_pixels': 213102, 'ignored_pixels (mapped to 0)': 19262, 'unlabelled_pixels (class 0 in _cl)': 21282706, 'pixels_used': 193840, 'original_classes_absent': [], 'consolidated_classes_absent': []}
- **test**: {'labelled_pixels': 194863, 'ignored_pixels (mapped to 0)': 32843, 'unlabelled_pixels (class 0 in _cl)': 23332561, 'pixels_used': 162020, 'original_classes_absent': [], 'consolidated_classes_absent': []}
