# Random Forest (MADOS): features that support / oppose each class

Mean **signed** SHAP value of the class output over the val pixels of that class, in percentage
points (pp) of predicted class probability. Positive = pushes the pixel towards the class,
negative = away from it. Up to 4 supporting features (each at least 25% of the class's largest value)
and up to 3 opposing features (mean below -0.5 pp) are listed. "none" = no feature, on average,
pushes pixels of that class away from it. Bands: B1 = 440 nm, B2 = 490, B3 = 560, B4 = 665, B5 = 705, B6 = 740,
B7 = 783, B8 = 842, B8A = 865, B11 = 1600, B12 = 2200 nm (MADOS band centres differ by a few nm; feature names kept
identical to the MARIDA RF). Other names are spectral indices or GLCM textures.

| Class | Pixels | Features that most support the class | Features that oppose it |
|---|---|---|---|
| Dense Sargassum | 1000 | NDVI (+15.89), NDWI (+11.57), FAI (+7.95), BSI (+7.27) | none |
| Foam | 369 | NRD (+7.85), CON (+6.20), NDVI (+3.63), DIS (+3.59) | B1 (-1.55), B12 (-1.00), COR (-0.66) |
| Jellyfish | 928 | B1 (+12.02), CON (+5.49), NDWI (+4.34), NDVI (+3.65) | none |
| Marine Debris | 1000 | FDI (+7.76), NDWI (+5.72), NDVI (+4.84), NDMI (+4.53) | none |
| Marine Water | 1000 | COR (+7.41), FDI (+6.20), NDWI (+5.04), NDMI (+4.90) | none |
| Natural Organic Material | 95 | NDVI (+5.75), FAI (+3.07), BSI (+2.11), B4 (+2.00) | B8A (-0.72) |
| Oil Platform | 1000 | B12 (+10.13), CON (+5.71), B11 (+5.65), BSI (+3.75) | B1 (-3.24) |
| Oil Spill | 1000 | NDWI (+5.51), CON (+5.05), NDMI (+4.78), B1 (+3.80) | none |
| Sea snot | 1000 | NDMI (+6.70), BSI (+5.53), B12 (+4.50), FDI (+4.37) | none |
| Sediment-Laden Water | 1000 | NRD (+11.81), NDMI (+9.89), CON (+7.20), FDI (+6.47) | none |
| Shallow Water | 1000 | NDWI (+6.00), B3 (+4.90), CON (+3.82), B2 (+3.23) | COR (-1.57) |
| Ship | 1000 | NDWI (+5.79), CON (+5.64), B11 (+5.29), B12 (+4.76) | none |
| Sparse Floating Algae | 627 | NDVI (+8.70), FAI (+5.89), NRD (+3.77), B4 (+3.64) | none |
| Turbid Water | 1000 | NDWI (+15.74), NDVI (+14.12), FAI (+8.83), NRD (+5.99) | none |
| Waves & Wakes | 1000 | NDWI (+4.10), FDI (+2.18), COR (+1.99), FAI (+1.72) | none |
