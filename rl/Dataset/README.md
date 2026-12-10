# Experiment traces

The experiments consume five preprocessed pandas dataframes:

| File | UEs | Size (bytes) |
| --- | ---: | ---: |
| `dataframe/resultsns3_20.pkl` | 20 | 43,217,937 |
| `dataframe/resultsns3_40.pkl` | 40 | 84,136,254 |
| `dataframe/resultsns3_60.pkl` | 60 | 121,711,878 |
| `dataframe/resultsns3_80.pkl` | 80 | 148,372,939 |
| `dataframe/resultsns3_100.pkl` | 100 | 182,412,971 |

The binary traces are intentionally not stored in Git because several files
exceed normal GitHub limits. Download the public dataset archive, extract it so
that the paths above exist, and verify it from the repository root with:

```bash
cd rl/Dataset
sha256sum --check manifest.sha256
```

The permanent dataset URL or DOI must be added here before the reproducibility
release. The checksums identify the exact files used for the reported results.
Raw and merged ns-3 outputs are not required to train or evaluate the agents.
