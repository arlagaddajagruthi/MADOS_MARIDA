# Random Forest (MARIDA): features that support / oppose each class

Mean **signed** SHAP value of the class output over the test pixels of that class, in percentage
points (pp) of predicted class probability. Positive = pushes the pixel towards the class,
negative = away from it. Up to 4 supporting features (each at least 25% of the class's largest value)
and up to 3 opposing features (mean below -0.5 pp) are listed. "none" = no feature, on average,
pushes pixels of that class away from it. Bands: B1 = 440 nm, B2 = 490, B3 = 560, B4 = 665, B5 = 705, B6 = 740,
B7 = 783, B8 = 842, B8A = 865, B11 = 1600, B12 = 2200 nm. Other names are spectral indices or GLCM textures.

| Class | Pixels | Features that most support the class | Features that oppose it |
|---|---|---|---|
| Clouds | 1000 | NDWI (+7.03), NDMI (+6.67), CON (+5.86), COR (+5.54) | none |
| Dense Sargassum | 760 | FAI (+13.36), NDVI (+12.74), NRD (+12.11), NDWI (+8.26) | none |
| Foam | 387 | CON (+12.43), DIS (+8.09), NRD (+4.48), NDVI (+4.08) | B1 (-1.62) |
| Marine Debris | 381 | FDI (+10.10), NDWI (+7.35), NDMI (+5.45), NDVI (+5.10) | none |
| Marine Water | 1000 | FDI (+8.62), B3 (+7.34), NRD (+5.95), NDWI (+5.39) | none |
| Natural Organic Material | 49 | NRD (+4.04), NDVI (+4.03), NDWI (+3.43), FAI (+1.63) | BSI (-2.58), NDMI (-0.54) |
| Sediment-Laden Water | 1000 | NRD (+13.56), CON (+8.19), FDI (+6.73), NDVI (+6.56) | none |
| Shallow Water | 1000 | NDWI (+6.42), FDI (+4.26), B8 (+2.28), NRD (+2.09) | B1 (-1.62), B3 (-1.53), B2 (-1.07) |
| Ship | 1000 | CON (+15.54), DIS (+6.77), B12 (+4.84) | none |
| Sparse Sargassum | 881 | NDVI (+12.62), NRD (+10.19), BSI (+6.90), FAI (+6.00) | COR (-1.16) |
| Turbid Water | 1000 | NRD (+11.24), NDVI (+10.27), NDWI (+7.78), FAI (+7.12) | none |
