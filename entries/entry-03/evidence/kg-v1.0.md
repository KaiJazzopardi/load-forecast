# Calendar knowledge release kg-v1.0

| Item | Value |
|---|---|
| RDF triples | 768 |
| Graph SHA-256 | `6b9de100dc11c34b0923a4b8ae99b85e67db8cb527b26b6aafe77dc54eb3f5cf` |
| Task 23 load CSV SHA-256 | `ef52f68fc8989d02ff2f2565134014eaf9707318a8389d4022cd38d44656fbce` |
| Calendar data window | Through 26 June 2020, as set in the task configuration |

Run `make kg-version` to rebuild and validate the graph and print its fingerprint. The command hashes the UTF-8 bytes of sorted canonical N-Triples, with an LF at the end of each line. Two local builds produced the fingerprint above.

The [competency questions](competency-questions.md) are tested against the graph built from the Task 23 load CSV. `make ci` runs those tests, prints the graph fingerprint, and runs the existing frozen forecasting gate.
