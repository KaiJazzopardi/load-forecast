# Calendar competency questions

The expected answers use the daily `holiday`, `Holiday_ID` and `school` flags in the Task 23 load CSV. Holiday names and the bridge-day definition come from Section 3 of the Task 23 notebook. The observed answers come from SPARQL queries on the packaged graph built from that dataset.

| Question | Expected from the source | Observed from the graph |
|---|---|---|
| Which named holidays or inferred bridge days fall in the forecast week starting 2 November 2019? | 3, 4 and 5 November carry holiday IDs 14, 15 and 16. The week contains no R1 bridge days. | 3 November, Separation from Colombia. 4 November, Flag Day. 5 November, Colón Day. |
| Was school scheduled for 15 April 2020 according to the dataset? | Yes. The daily school flag is 1 from 2 March through 29 May, with a 0 on each side of the interval. | The planned term returned is 2 March–29 May 2020. |
| Which dates does the Panama calendar identify as bridge days, and which recorded holiday is each one linked to? | Applying R1 to the daily flags gives 15 bridge dates, each linked to the adjacent flagged holiday. For example, 16 August 2019 links to the Foundation of Panama City holiday on 15 August. | The query returns the 15 expected date-and-holiday pairs, including the August example. |

The school answer describes the dataset's plan. The notebook specifically flags its April–May 2020 school data, so this answer cannot establish that schools were physically open. A bridge-day classification describes the rule output and does not establish that people took the day off.

The [regression tests](../../../tests/test_calendar_kb.py) list the exact expected rows for all three questions, including all 15 bridge-day pairs. They query the graph built from the full Task 23 load CSV through the configured data window and run through the existing `make ci` test target.
