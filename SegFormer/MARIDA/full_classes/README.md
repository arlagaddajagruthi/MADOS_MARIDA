# SegFormer-B0 on MARIDA, 11 classes

SegFormer-B0 (HuggingFace `transformers`, trained from scratch) on MARIDA, with the MariNeXt training recipe and
test protocol. Code: `../../segformer/`. Overview, input choice and recipe: `../../README.md`.

## Classes

| Id | Class | Original MARIDA classes |
|---|---|---|
| 1 | Marine Debris | Marine Debris |
| 2 | Dense Sargassum | Dense Sargassum |
| 3 | Sparse Sargassum | Sparse Sargassum |
| 4 | Natural Organic Material | Natural Organic Material |
| 5 | Ship | Ship |
| 6 | Clouds | Clouds |
| 7 | Marine Water | Marine Water, Waves, Cloud Shadows, Wakes, Mixed Water |
| 8 | Sediment-Laden Water | Sediment-Laden Water |
| 9 | Foam | Foam |
| 10 | Turbid Water | Turbid Water |
| 11 | Shallow Water | Shallow Water |

## Run

```bash
python run_pipeline.py                        # run 1 (seed 0), 19 channels -> results_19ch/
python run_pipeline.py --runs 1 2 3 4 5       # five runs (seeds 0..4)
python run_pipeline.py --features bands11     # the 11 bands only           -> results_11band/
python run_pipeline.py --stages compare       # rebuild 99_comparison only
```

## Compared with (`results_*/99_comparison/comparison_report.md`, same test pixels)

- SegFormer with the other input (19 channels or 11 bands), when it has been run
- MariNeXt 19ch, 11 classes
- MariNeXt 11-band, 11 classes
- Random Forest 25 features, 11 classes
