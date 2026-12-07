# Distinct-road training and independent Brazil test

Validation selected **top2_bce** before test preparation. Its seeds found **[1, 1, 2]** mapped flooded road locations within20 distinct-source-road checks, averaging **6.7% precision**.

The previous expanded road-focused checkpoints found **[1, 1, 1]**, averaging **5.0%** on the identical distinct-road test. The new validation-selected family's difference is **+1.7 percentage points**. This is a descriptive result on one event, not a general performance guarantee.

This is a new May2024 Brazil event. Targets are conservative CEMS P06 model-assisted exposure proxies, with an8h36m image/label timing difference. They do not establish verified passability. One selected location per sourceway is counted; flooding elsewhere on that road earns no credit.

| Model | Flooded /20 distinct roads | Precision | Full-row AP |
| --- | ---: | ---: | ---: |
| mean_bce_2026 | 1 | 5.0% | 0.102 |
| top2_bce_2026 | 1 | 5.0% | 0.103 |
| top2_rank_2026 | 2 | 10.0% | 0.103 |
| mean_bce_2027 | 1 | 5.0% | 0.111 |
| top2_bce_2027 | 1 | 5.0% | 0.112 |
| top2_rank_2027 | 1 | 5.0% | 0.112 |
| mean_bce_2028 | 1 | 5.0% | 0.104 |
| top2_bce_2028 | 2 | 10.0% | 0.110 |
| top2_rank_2028 | 2 | 10.0% | 0.107 |
| original_post_logistic | 1 | 5.0% | 0.112 |
| Germany_only_2026 | 0 | 0.0% | 0.099 |
| frozen_head_2026 | 0 | 0.0% | 0.099 |
| FloodNet_2026 | 2 | 10.0% | 0.105 |
| Germany_only_2027 | 2 | 10.0% | 0.105 |
| frozen_head_2027 | 1 | 5.0% | 0.103 |
| FloodNet_2027 | 1 | 5.0% | 0.102 |
| Germany_only_2028 | 1 | 5.0% | 0.098 |
| frozen_head_2028 | 1 | 5.0% | 0.098 |
| FloodNet_2028 | 2 | 10.0% | 0.101 |
| multievent_road_2026 | 1 | 5.0% | 0.105 |
| multievent_road_2027 | 0 | 0.0% | 0.125 |
| multievent_road_2028 | 1 | 5.0% | 0.119 |
| multievent_global_2026 | 1 | 5.0% | 0.102 |
| multievent_global_2027 | 1 | 5.0% | 0.104 |
| multievent_global_2028 | 0 | 0.0% | 0.106 |
| expanded_road_2026 | 1 | 5.0% | 0.105 |
| expanded_road_2027 | 1 | 5.0% | 0.106 |
| expanded_road_2028 | 1 | 5.0% | 0.104 |
| expanded_global_2026 | 2 | 10.0% | 0.096 |
| expanded_global_2027 | 1 | 5.0% | 0.099 |
| expanded_global_2028 | 0 | 0.0% | 0.103 |

The identical distinct-road random queue averages 2.16 flooded locations per20 checks. Three seeds reuse one event and are not independent geographic replications.

All earlier evaluations remain frozen. The new test is now frozen too. Do not select models or retune using these results. Read [protocol](../../results/distinct_roads/protocol.json), [held-out metrics](../../results/distinct_roads/heldout/metrics.json), [queue evidence](../../results/distinct_roads/heldout/selected_family_queue.jpg), and [verification](../../results/distinct_roads/heldout/local_verification.json).
