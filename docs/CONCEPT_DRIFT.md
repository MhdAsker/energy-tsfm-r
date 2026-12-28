# Distribution and error monitoring

Phase 5 monitors five signals in independent channels. Each channel has a physical or
observational meaning.

| Channel | Signal | Observation clock |
|---|---|---|
| Covariate | Distance of a trailing standardized market mean from the development reference | Forecast issue |
| Representation | Equivalent distance in six frozen Mini components | Forecast issue |
| Prediction | Departure of recent expert spreads from their development means | Forecast issue |
| Retrieval | Trailing analogue distance and disagreement departure | Forecast issue |
| Error | One-sided discounted CUSUM of published auction absolute errors | ID-AEP availability |

Distribution windows contain 48 preceding or current available snapshots. The error
monitor accumulates standardized deviation above a development baseline with a positive
slack and an upper bound on the size of one update. It detects sustained deterioration
of released reference error. It provides evidence that can be compared with the
covariate and predictive alarms. Covariate departure alone establishes distribution shift.

The experiment compares alarms above validation 90th and 95th percentiles. The responsive
policy transfers some retrieval weight to auction on retrieval alerts and some A06 weight
to auction on error alerts. Other channels are diagnostic and can contribute as features
inside the full gate. The configuration search includes zero transfer and a separate
fixed positive stress policy. Quarterly refitting is tracked as a distinct strategy.
Automatic expert resetting and retraining are outside the evaluated drift policies.

Adaptation delay is evaluated from a retrospectively identified stable change in dominant
economic relevance. The response is the first issue whose weight vector differs from
the pre-transition vector by at least 0.20 in L1 distance. The check is censored after
12 further issues. The observed discrete-time delay combines irregular archive sampling,
the gate’s policy, and any relevant delayed feedback. Before/after drift-event summaries
are observational comparisons. [Page-Hinkley and CUSUM implementation context](https://github.com/online-ml/river/blob/main/river/drift/page_hinkley.py).
