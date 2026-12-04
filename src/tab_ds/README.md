# Tabular workflows

- `explore/`: table and signal notebooks, notebook helpers, and `tests/`.
- `feat_eng/`: time-series feature extraction and signal/feature verification.
- `generate_ds.py`: separate merged-dataset preparation workflow.

Run scripts from the project root, for example:

```text
python -m src.tab_ds.feat_eng.extract_shot_features --help
python -m src.tab_ds.feat_eng.plot_shot_features --help
python -m src.tab_ds.feat_eng.verify_trend_features --help
python -m unittest discover -s src/tab_ds/explore/tests
```

Both notebooks display plots inline only; they have no image-export option.
Sweetviz HTML reports and manually saved feature decisions remain available.
The standalone feature-verification plot script still exports its diagnostic images.

Expensive table analyses reuse three plainly named files in `explore/cache/`:

- `shot_profile.html` and `trend_profile.html`: native Sweetviz reports.
- `distribution_tests.csv`: flat statistical results, including p/q values.

If a file exists, it is loaded. Otherwise it is computed and saved. Set
`FORCE_RECOMPUTE = True` in the first notebook cell to replace these files.
There is no automatic invalidation: force recomputation after changing data,
exclusions, selected strata, tests, permutation count or correction settings.
The CSV is loaded directly into pandas; display ranking is rebuilt from it.
All other table calculations and plots run normally. No pickle files, hashes,
manifests or nested cache directories are used.

Signal inspection reads `processed/curve_start_time_us.csv`; if absent or forced,
it rebuilds that file from the raw signal TSV. Other signal operations run normally.
Execute notebooks manually and restart the kernel after editing imported helpers.
