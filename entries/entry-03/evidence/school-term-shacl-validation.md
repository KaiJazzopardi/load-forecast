# Task 14 — Validate school-term provenance in CI

The school term dates are derived from runs of the `school` flag in the Task 23 load CSV. The graph now identifies that column as `cal:task23SchoolFlags` and uses `prov:wasDerivedFrom` to link each planned term to it. The SHACL property shape requires that specific value and permits at most one source value per term.

| Change | Git commit | GitHub Actions evidence |
|---|---|---|
| Omit the source link for `cal:term_20200302`, the planned term starting 2 March 2020 | [048009b](https://github.com/KaiJazzopardi/load-forecast/commit/048009b23007f65c387c17962ab68bcf7ca2d588) | [Failing run](https://github.com/KaiJazzopardi/load-forecast/actions/runs/49002971296) |
| Attach the required source to that term using the same builder logic as for every other term | [7398718](https://github.com/KaiJazzopardi/load-forecast/commit/7398718a5a071466e5623515d12bdf1f3e4bc9c4) | [Corrected run](https://github.com/KaiJazzopardi/load-forecast/actions/runs/49003059422) |

The failing run reports `HasValueConstraintComponent` on focus node `cal:term_20200302` and path `prov:wasDerivedFrom`. The corrected graph links all 17 terms to the expected source and contains 787 triples. Its SHA-256 is `3689c86c2b548983b8e4a9b0d36c215ef27ca231ad325d30a7ce8cc693b9254b`.

The shape checks that the graph names the expected source. A term with incorrect dates could still pass if its dates satisfy the date constraints and it carries that source link. Checking the dates against the CSV requires a separate data comparison.
