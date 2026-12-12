"""Build and query the Panama holiday and school calendar graph."""

from hashlib import sha256
from itertools import pairwise

import numpy as np
import pandas as pd
from pyshacl import validate as shacl_validate
from rdflib import PROV, RDF, RDFS, XSD, Graph, Literal, Namespace
from rdflib.compare import to_canonical_graph

from .config import load_config
from .data import FILES, get_raw

CAL = Namespace("http://example.org/panama-calendar#")
SCHOOL_SOURCE = CAL.task23SchoolFlags
HOLIDAY_NAMES = {1: "New Year's Day", 2: "Martyrs' Day", 3: "Carnival Saturday", 4: "Carnival Sunday", 5: "Carnival Monday",
                 6: "Carnival Tuesday", 7: "Ash Wednesday", 8: "Holy Thursday", 9: "Good Friday", 10: "Holy Saturday",
                 11: "Easter Sunday", 12: "Labour Day", 13: "Foundation of Panama City", 14: "Separation from Colombia",
                 15: "Flag Day", 16: "Colón Day", 17: "Uprising of Los Santos", 18: "Independence from Spain",
                 19: "Mothers' Day", 20: "Christmas Eve", 21: "Christmas Day", 22: "New Year's Eve"}
PERIODS = {"Carnival": [3, 4, 5, 6, 7], "HolyWeek": [8, 9, 10, 11], "PatrioticNovember": [14, 15, 16, 17, 18],
           "ChristmasNewYear": [20, 21, 22, 1]}
PERIOD_OF = {i: p for p, ids in PERIODS.items() for i in ids}
SHAPES = """
@prefix sh: <http://www.w3.org/ns/shacl#> . @prefix xsd: <http://www.w3.org/2001/XMLSchema#> .
@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> . @prefix cal: <http://example.org/panama-calendar#> .
@prefix prov: <http://www.w3.org/ns/prov#> .
cal:HolidayShape a sh:NodeShape ; sh:targetClass cal:Holiday ;
  sh:property [ sh:path cal:onDate ; sh:datatype xsd:date ; sh:minCount 1 ; sh:maxCount 1 ] ;
  sh:property [ sh:path cal:ofType ; sh:class cal:HolidayType ; sh:minCount 1 ; sh:maxCount 1 ] .
cal:HolidayTypeShape a sh:NodeShape ; sh:targetClass cal:HolidayType ;
  sh:property [ sh:path rdfs:label ; sh:minCount 1 ] ;
  sh:property [ sh:path cal:datasetId ; sh:datatype xsd:integer ; sh:minCount 1 ; sh:maxCount 1 ] .
cal:BridgeShape a sh:NodeShape ; sh:targetClass cal:BridgeDay ;
  sh:property [ sh:path cal:weekday ; sh:in ( 0 1 2 3 4 ) ; sh:minCount 1 ] ;
  sh:property [ sh:path cal:adjacentTo ; sh:class cal:Holiday ; sh:minCount 1 ] ;
  sh:property [ sh:path cal:derivedBy ; sh:minCount 1 ] .
cal:SchoolTermShape a sh:NodeShape ; sh:targetClass cal:SchoolTerm ;
  sh:property [ sh:path cal:startDate ; sh:datatype xsd:date ; sh:minCount 1 ; sh:maxCount 1 ; sh:lessThanOrEquals cal:endDate ] ;
  sh:property [ sh:path cal:endDate ; sh:datatype xsd:date ; sh:minCount 1 ; sh:maxCount 1 ] ;
  sh:property [ sh:path prov:wasDerivedFrom ; sh:maxCount 1 ; sh:hasValue cal:task23SchoolFlags ] .
"""
CQ = {
    "CQ1 · non-working days in the week of 2 Nov 2019": """
        SELECT ?d ?what WHERE {
          { ?h a cal:Holiday ; cal:onDate ?d ; cal:ofType/rdfs:label ?what }
          UNION { ?b a cal:BridgeDay ; cal:onDate ?d . BIND("bridge day (R1)" AS ?what) }
          FILTER(?d >= "2019-11-02"^^xsd:date && ?d <= "2019-11-08"^^xsd:date) } ORDER BY ?d""",
    "CQ2 · is school in session on 15 Apr 2020?": """
        SELECT ?s ?e WHERE { ?t a cal:SchoolTerm ; cal:startDate ?s ; cal:endDate ?e .
          FILTER(?s <= "2020-04-15"^^xsd:date && ?e >= "2020-04-15"^^xsd:date) }""",
    "CQ3 · days the rules add to a holiday period": """
        SELECT ?p (COUNT(?x) AS ?n) WHERE { ?x a cal:PeriodDay ; cal:inPeriod ?pp . BIND(STRAFTER(STR(?pp), "#") AS ?p) }
        GROUP BY ?p ORDER BY ?p""",
}
BRIDGE_PROVENANCE_CQ = """
    SELECT ?bridgeDate ?holidayDate ?holidayName WHERE {
      ?bridge a cal:BridgeDay ; cal:onDate ?bridgeDate ;
        cal:adjacentTo ?holiday ; cal:derivedBy "R1" .
      ?holiday a cal:Holiday ; cal:onDate ?holidayDate ; cal:ofType/rdfs:label ?holidayName .
    } ORDER BY ?bridgeDate ?holidayDate ?holidayName
"""
NS = {"cal": CAL, "rdfs": RDFS, "xsd": XSD}


def calendar_days(df: pd.DataFrame) -> pd.DataFrame:
    """Roll up the hourly calendar flags to one row per day."""
    days = df.groupby(df.index.normalize()).agg(
        holiday=("holiday", "max"), hid=("Holiday_ID", "max"), school=("school", "max")
    )
    days.index.name = "date"
    days["weekday"] = days.index.day_of_week
    days[["holiday", "hid", "school"]] = days[["holiday", "hid", "school"]].astype(int)
    return days


def derive_rules(d: pd.DataFrame):
    """R1 bridge days and R2 period days: facts the dataset does not state, derived by rule (provenance kept in the graph)."""
    off_day = (d.holiday == 1) | (d.weekday >= 5)
    nxt_h, prv_h = d.holiday.shift(-1, fill_value=0).eq(1), d.holiday.shift(1, fill_value=0).eq(1)
    nxt_w, prv_w = d.weekday.shift(-1, fill_value=0).ge(5), d.weekday.shift(1, fill_value=0).ge(5)
    bridges = d.index[~off_day & ((prv_h & nxt_w) | (prv_w & nxt_h))]
    period_days = []
    for p, ids in PERIODS.items():
        hd = d.index[d.hid.isin(ids)]
        for a, b in pairwise(hd):
            if 1 < (b - a).days <= 6:                      # R2: working days between two holidays of one period
                period_days += [(day, p) for day in pd.date_range(a + pd.Timedelta(days=1), b - pd.Timedelta(days=1))]
    return bridges, period_days


def school_terms(d: pd.DataFrame):
    s = d.school.values
    starts = d.index[(s == 1) & (np.r_[0, s[:-1]] == 0)]
    ends = d.index[(s == 1) & (np.r_[s[1:], 0] == 0)]
    return list(zip(starts, ends))


def build_kb(d: pd.DataFrame) -> Graph:
    g = Graph(); g.bind("cal", CAL)
    for p in PERIODS:
        g.add((CAL[p], RDF.type, CAL.HolidayPeriod))
    for i, name in HOLIDAY_NAMES.items():
        ht = CAL[f"type{i}"]
        g.add((ht, RDF.type, CAL.HolidayType)); g.add((ht, RDFS.label, Literal(name)))
        g.add((ht, CAL.datasetId, Literal(i, datatype=XSD.integer)))
        if i in PERIOD_OF:
            g.add((ht, CAL.inPeriod, CAL[PERIOD_OF[i]]))
    for day, r in d[d.holiday == 1].iterrows():
        n = CAL[f"hol_{day:%Y%m%d}"]
        g.add((n, RDF.type, CAL.Holiday)); g.add((n, CAL.onDate, Literal(day.date(), datatype=XSD.date)))
        g.add((n, CAL.ofType, CAL[f"type{r.hid}"]))
    bridges, period_days = derive_rules(d)
    for day in bridges:
        n = CAL[f"bridge_{day:%Y%m%d}"]
        g.add((n, RDF.type, CAL.BridgeDay)); g.add((n, CAL.onDate, Literal(day.date(), datatype=XSD.date)))
        g.add((n, CAL.weekday, Literal(int(day.day_of_week), datatype=XSD.integer))); g.add((n, CAL.derivedBy, Literal("R1")))
        for nb in [day - pd.Timedelta(days=1), day + pd.Timedelta(days=1)]:
            if nb in d.index and d.loc[nb, "holiday"] == 1:
                g.add((n, CAL.adjacentTo, CAL[f"hol_{nb:%Y%m%d}"]))
    for day, p in period_days:
        n = CAL[f"period_{day:%Y%m%d}"]
        g.add((n, RDF.type, CAL.PeriodDay)); g.add((n, CAL.onDate, Literal(day.date(), datatype=XSD.date)))
        g.add((n, CAL.inPeriod, CAL[p])); g.add((n, CAL.derivedBy, Literal("R2")))
    g.bind("prov", PROV)
    g.add((SCHOOL_SOURCE, RDF.type, PROV.Entity))
    g.add((SCHOOL_SOURCE, RDFS.label, Literal("Task 23 load CSV, school column")))
    for a, b in school_terms(d):
        n = CAL[f"term_{a:%Y%m%d}"]
        g.add((n, RDF.type, CAL.SchoolTerm))
        g.add((n, CAL.startDate, Literal(a.date(), datatype=XSD.date))); g.add((n, CAL.endDate, Literal(b.date(), datatype=XSD.date)))
        g.add((n, PROV.wasDerivedFrom, SCHOOL_SOURCE))
    return g


def build_task_calendar() -> Graph:
    """Build the release graph from the Task 23 load CSV and configured data window."""
    config = load_config()
    raw_dir = config["data_dir"] / "raw" / "panama_load"
    path = get_raw(FILES["load"], raw_dir, config["kaggle_handle"])
    hourly = pd.read_csv(
        path, usecols=["datetime", "holiday", "Holiday_ID", "school"],
        parse_dates=["datetime"], index_col="datetime",
    )
    return build_kb(calendar_days(hourly.loc[:config["data_end"]]))


def kb_day_features(g: Graph, index: pd.DatetimeIndex) -> pd.DataFrame:
    q = lambda s: [tuple(r) for r in g.query(s, initNs=NS)]
    f = pd.DataFrame(index=index)
    hol = {pd.Timestamp(str(d)): int(i) for d, i in q("SELECT ?d ?i WHERE { ?h a cal:Holiday ; cal:onDate ?d ; cal:ofType/cal:datasetId ?i }")}
    bri = {pd.Timestamp(str(d)) for (d,) in q("SELECT ?d WHERE { ?b a cal:BridgeDay ; cal:onDate ?d }")}
    per_code = {p: k + 1 for k, p in enumerate(PERIODS)}
    per = {pd.Timestamp(str(d)): per_code[str(p).split("#")[1]] for d, p in
           q("""SELECT ?d ?p WHERE { { ?h a cal:Holiday ; cal:onDate ?d ; cal:ofType/cal:inPeriod ?p }
                UNION { ?x a cal:PeriodDay ; cal:onDate ?d ; cal:inPeriod ?p } }""")}
    terms = [(pd.Timestamp(str(a)), pd.Timestamp(str(b))) for a, b in q("SELECT ?a ?b WHERE { ?t a cal:SchoolTerm ; cal:startDate ?a ; cal:endDate ?b }")]
    f["kb_holiday"] = f.index.map(lambda d: int(d in hol)); f["kb_type"] = f.index.map(lambda d: hol.get(d, 0))
    f["bridge"] = f.index.map(lambda d: int(d in bri)); f["period"] = f.index.map(lambda d: per.get(d, 0))
    f["kb_school"] = f.index.map(lambda d: int(any(a <= d <= b for a, b in terms)))
    if hol:
        hd = np.array(sorted(hol), dtype="datetime64[ns]"); di = f.index.values
        nxt = np.searchsorted(hd, di, side="left"); prv = np.searchsorted(hd, di, side="right") - 1
        f["days_to_hol"] = np.clip(np.where(nxt < len(hd), (hd[np.minimum(nxt, len(hd) - 1)] - di) / np.timedelta64(1, "D"), 99), 0, 14)
        f["days_since_hol"] = np.clip(np.where(prv >= 0, (di - hd[np.maximum(prv, 0)]) / np.timedelta64(1, "D"), 99), 0, 14)
    else:
        f["days_to_hol"] = f["days_since_hol"] = 14
    f["special"] = ((f.kb_holiday == 1) | (f.bridge == 1)).astype(int)
    return f


def validate_calendar(graph: Graph):
    """Validate a calendar graph against the project's SHACL shapes."""
    shapes = Graph().parse(data=SHAPES, format="turtle")
    return shacl_validate(graph, shacl_graph=shapes)


def graph_fingerprint(graph: Graph) -> str:
    """Hash canonical N-Triples in sorted order, including a final LF."""
    canonical = to_canonical_graph(graph)
    lines = sorted(canonical.serialize(format="nt").splitlines())
    return sha256(("\n".join(lines) + "\n").encode("utf-8")).hexdigest()


def main() -> None:
    graph = build_task_calendar()
    conforms, _, report = validate_calendar(graph)
    if not conforms:
        raise SystemExit(report)
    print(f"Calendar graph: {len(graph)} triples")
    print(f"Calendar SHA-256: {graph_fingerprint(graph)}")


if __name__ == "__main__":
    main()
