# MLflow run record snapshot

This file mirrors the key run metadata needed to inspect the Entry 2 results without access to the local MLflow server. Values were read from the `load_forecast` experiment on 1 December 2026. Full run records and artifacts remain in the local MLflow tracking store.

## Split evaluations

| Run ID | Protocol | Model weekly MAPE | Official weekly MAPE | Model daily-peak MAPE | Official daily-peak MAPE | Seed | Code commit | Code dirty | Evaluation SHA-256 | Frozen holdout SHA-256 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| `cc15ff7e9d084d5985798cb25d24868c` | Random | 3.5293% | 4.2851% | 3.3300% | 3.5234% | 3217 | `b2f6f7f472ec2bc7d7c3f3e29644385a05fc54e5` | false | `d2872c04be99b9a58d9360df0ad62b0c6a9da3835c28eb8c2986b2aa6aad12ec` | `e18607b9121e09b3e64c2b93dcbdc5eb8ddd8fb1f491dd318e50afc1a277b7e7` |
| `0d07dc26ae4742c1abdfa15bf3a1bf3f` | Forward | 4.2114% | 4.4863% | 4.0713% | 3.6514% | 3217 | `b2f6f7f472ec2bc7d7c3f3e29644385a05fc54e5` | false | `e18607b9121e09b3e64c2b93dcbdc5eb8ddd8fb1f491dd318e50afc1a277b7e7` | `e18607b9121e09b3e64c2b93dcbdc5eb8ddd8fb1f491dd318e50afc1a277b7e7` |

The random evaluation has its own sampled-week fingerprint. Both the forward evaluation and the frozen holdout use the configured holdout fingerprint.

## Training runs and registered versions

| Run ID | Train start | Seed | Holdout weekly MAPE | Holdout daily-peak MAPE | Official weekly MAPE | Registry version | Code commit | Code dirty |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `6e1f6967bfb74e9889af2491b5ada95f` | 2015-02-07 | 3217 | 4.2114% | 4.0713% | 4.4863% | 1 | `bc017c3742d9805fef9435f0820b3d777f1df6e1` | false |
| `0bd2fa18d3274760b82dba6f9db517cc` | 2016-02-07 | 3217 | 4.2513% | 4.1421% | 4.4863% | 2 | `bc017c3742d9805fef9435f0820b3d777f1df6e1` | false |
| `12da9b340d0c45e4b9d4d6095e6ccd6d` | 2016-01-01 | 3217 | 4.2019% | 4.0469% | 4.4863% | 3 | `bc017c3742d9805fef9435f0820b3d777f1df6e1` | false |

The training runs share these data fingerprints:

| Fingerprint tag | SHA-256 |
| --- | --- |
| Load CSV | `ef52f68fc8989d02ff2f2565134014eaf9707318a8389d4022cd38d44656fbce` |
| Official-forecast CSV | `002a40a01b7d7209ae791bb85d7ad2f9c9b5a49754e30e09258e56805b805dac` |
| Combined raw data | `45d9810bb6b52236ecb18a5ab3cedafba84b3718be61628f55f4f73865c56907` |
| Processed data frame | `2b8cb97cbd9867e815313f34e75a32131ae926c7c4bc434deca3d8c06a74197f` |
| Frozen holdout | `e18607b9121e09b3e64c2b93dcbdc5eb8ddd8fb1f491dd318e50afc1a277b7e7` |

Each training run also records the configured parameters, gate result and logged model. Version 1 is the final `champion` alias after the rollback demonstration from version 3.

## Retrospective monitoring run

| Run ID | Period | Source model run | Weeks | Mean weekly MAPE | Maximum weekly MAPE | Composite PSI alert | PSI–MAPE correlation | Code commit | Code dirty |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `51d72ecac40f4097b27f31706335c81b` | 2020-01-04 to 2020-06-20 | `12da9b340d0c45e4b9d4d6095e6ccd6d` | 25 | 6.2503% | 19.5546% | 3.9604; 25/25 weeks above | −0.3204 | `6e4a13013c5ac21043c2f8f737a0eb5c6c19ed67` | false |

The run logged the per-week composite PSI, weekly MAPE, trailing 13-week MAPE and alert/trigger flags, plus the same-axis PNG and weekly CSV. Its parameters record the four drift features, 10 PSI bins, 2015–2016 reference period, 2017–2018 calibration period, 95th-percentile alert limit, and two-week persistence rule. The source data-frame SHA-256 is `2b8cb97cbd9867e815313f34e75a32131ae926c7c4bc434deca3d8c06a74197f`; the source raw-data SHA-256 is `45d9810bb6b52236ecb18a5ab3cedafba84b3718be61628f55f4f73865c56907`; the frozen holdout SHA-256 is `e18607b9121e09b3e64c2b93dcbdc5eb8ddd8fb1f491dd318e50afc1a277b7e7`.
