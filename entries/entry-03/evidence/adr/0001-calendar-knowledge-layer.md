# ADR 0001 — Panama calendar knowledge representation

Status: accepted

## Context

The weekly forecast uses holiday and planned-school flags from the Panama dataset. A dispatch briefing can also use named holidays and explain why an otherwise ordinary weekday was classified as a bridge day. The [competency questions](../competency-questions.md) check both uses.

## Options

| Representation | What it would support | Cost |
|---|---|---|
| Daily CSV keyed by ISO date | The forecast can join by date. A row can hold the school flag, holiday name, bridge rule and the date of the holiday that triggered it. | Term boundaries require grouping contiguous rows or storing a second table. New relations may require additional columns or joined tables. |
| Existing RDF graph | One SPARQL query can follow a bridge day to the holiday occurrence and then to its named holiday type. A school term can be queried as a date interval. SHACL checks structure and types. | The build, graph queries and shapes need maintenance alongside the forecast's feature extraction. |

## Decision

Reuse the notebook's existing RDF graph for the first knowledge release. That lets us answer all three questions from the same representation and follow each bridge day to the recorded holiday behind it. A daily table could also answer all three questions and would be simple to inspect. Reusing the graph saves rebuilding those relationships while requiring RDF tooling and queries. The forecasting model consumes daily features produced from the graph.

## Schema and identifiers

| Class | Identifier | Main relations or properties |
|---|---|---|
| Holiday type | Dataset holiday ID, e.g. `type13` | `datasetId`, label, optional `inPeriod` |
| Holiday occurrence | Date, e.g. `hol_20190815` | `onDate`, `ofType` → holiday type |
| Bridge day | Date, e.g. `bridge_20190816` | `onDate`, `weekday`, `adjacentTo` → holiday occurrence, `derivedBy` → R1 |
| Holiday period | Named key, e.g. `PatrioticNovember` | Referenced by holiday types and inferred period days |
| Inferred period day | Date in the current build | `onDate`, `inPeriod` → holiday period, `derivedBy` → R2 |
| Planned school term | Start date, e.g. `term_20200302` | `startDate`, `endDate`. Adding an earlier term leaves existing term IDs intact. |

A school term's dates describe the supplied plan. A bridge day is a rule-derived classification. Forecast evaluation requires a separate check that the source calendar facts were available by the forecast cutoff.
