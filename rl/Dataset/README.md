# Experiment traces

The experiments consume five preprocessed pandas dataframes:

| File | UEs | Size (bytes) |
| --- | ---: | ---: |
| `dataframe/resultsns3_20.pkl` | 20 | 43,217,937 |
| `dataframe/resultsns3_40.pkl` | 40 | 84,136,254 |
| `dataframe/resultsns3_60.pkl` | 60 | 121,711,878 |
| `dataframe/resultsns3_80.pkl` | 80 | 148,372,939 |
| `dataframe/resultsns3_100.pkl` | 100 | 182,412,971 |

Download [leo-ntn-traces.zip](https://github.com/CaioBBrasil/distributedCaviar_NTNhandover/releases/download/v1.0.0/leo-ntn-traces.zip)
from the [v1.0.0 release](https://github.com/CaioBBrasil/distributedCaviar_NTNhandover/releases/tag/v1.0.0).
The archive contains the five processed traces under `dataframe/`.

From the root of the cloned repository, run:

```bash
cd rl/Dataset
curl --fail --location --output leo-ntn-traces.zip \
  https://github.com/CaioBBrasil/distributedCaviar_NTNhandover/releases/download/v1.0.0/leo-ntn-traces.zip
unzip -n leo-ntn-traces.zip
sha256sum --check manifest.sha256
```

All five entries should report `OK`. Extraction preserves any existing files,
and the checksums verify that the traces match those used for the reported
results. See the [experiment README](../README.md) for training and evaluation.
