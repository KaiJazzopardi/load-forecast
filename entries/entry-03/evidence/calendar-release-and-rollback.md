# Task 16 — Calendar release and rollback

[PR #1](https://github.com/KaiJazzopardi/load-forecast/pull/1) merged the corrected school-term source change into `entry-03`. Every planned school term now links to the school column in the Task 23 load CSV. The annotated `kg-v1.1` tag points to the merge commit. The validation evidence shows the [faulty run](https://github.com/KaiJazzopardi/load-forecast/actions/runs/49002971296) and [corrected run](https://github.com/KaiJazzopardi/load-forecast/actions/runs/49003059422).

| Version | Commit | RDF triples | Graph SHA-256 |
|---|---|---:|---|
| [kg-v1.0](https://github.com/KaiJazzopardi/load-forecast/tree/kg-v1.0) | `274bb5864783a73b169f5055aaeb5d6ac63023d6` | 768 | `6b9de100dc11c34b0923a4b8ae99b85e67db8cb527b26b6aafe77dc54eb3f5cf` |
| [kg-v1.1](https://github.com/KaiJazzopardi/load-forecast/tree/kg-v1.1) | `88846c55d31e9e0fbbbeece171833c2be142ef9a` | 787 | `3689c86c2b548983b8e4a9b0d36c215ef27ca231ad325d30a7ce8cc693b9254b` |

After publishing `kg-v1.1`, I switched an isolated Git checkout from `kg-v1.1` to `kg-v1.0` and back, running `make kg-version` with the same Task 23 CSV after each switch. All three builds passed their release's SHACL validation and matched the fingerprint in the corresponding tag. The rollback reproduced both the original triple count and the original fingerprint.

For a release change, rebuild the RDF graph from the tagged builder and fingerprinted source CSV and rerun SHACL plus the competency-question tests. The forecasting path queries the graph directly for calendar features. If a change affects those features, replay the frozen holdout gate before using newly generated forecasts.

[Original tag CI](https://github.com/KaiJazzopardi/load-forecast/actions/runs/49001653745) · [New tag CI](https://github.com/KaiJazzopardi/load-forecast/actions/runs/49005266825)
