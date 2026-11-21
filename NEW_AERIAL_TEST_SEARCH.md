# Independent new aerial flooded-road test search

Search checked 21 November 2026. **No new qualifying test event has been secured.** The target is directly reviewed flooded/clear road support on the actual aerial acquisition, from an event outside all prior training, validation and tests. Extent overlap, AI road interpretation and a different crop from an already used event do not satisfy that requirement.

| Source checked | Finding | Decision |
| --- | --- | --- |
| [CRASAR release](https://huggingface.co/datasets/CRASAR/CRASAR-U-DROIDs/raw/main/README.md), [road benchmark paper](https://arxiv.org/html/2512.12128v1) | Current repository revision remains `5b7d32ca39ec441edcf79390c04ff61a34763417`, with 52 road-annotation files. Released flood events overlap this project's prior roles. Paper examples at Debby/Helene do not establish a downloadable independently annotated test release. | No qualifying new released event found. |
| [FWISD paper](https://www.mdpi.com/2072-4292/18/2/281) | Direct road-passable/road-flooded labels and annotation review, from Francine 2024. | Francine is already evaluated and audited; preserve its freeze. |
| [Jiujiang dataset paper](https://doi.org/10.11922/11-6035.noda.2025.0188.zh) | Road and flooded-road masks, Jiujiang 2022. | Event already entered previous training; not a new test event. |
| [FloodNet](https://arxiv.org/abs/2012.02951) | Road flooding labels from Harvey. | Already used for training. Its official test folder cannot make Harvey a new independent event. |
| [SpaceNet 8](https://spacenet.ai/sn8-challenge/) | Flooded roads in Germany 2021 and Louisiana/Ida 2021. | Events already used in this project. |
| [AIFloodSense](https://www.mdpi.com/2072-4292/18/6/938) | Reviewed water/building/sky masks, not road annotations. | Useful AI-assisted development source; not independent road test truth. |
| [FRED](https://arxiv.org/abs/2605.22018) | Road/water labels from Australian vehicle-camera sequences. | Different viewpoint; the user selected aerial imagery. No silent substitution. |
| [RescueNet](https://pmc.ncbi.nlm.nih.gov/articles/PMC10733412/) | Clear/blocked road categories, Michael 2018. | Blockage differs from inundation; Michael already used. |
| [China multi-event UAV study](https://www.mdpi.com/2072-4292/16/21/4052) | Water segmentation. The article states the data are unavailable due to ethical restrictions. | Neither accessible new road labels nor a usable independent test release. |
| [DeepFlood](https://pmc.ncbi.nlm.nih.gov/articles/PMC11830099/) | Reviewed water/inundated-vegetation extents. | Not direct road-surface verification; Matthew/Florence also already used. |

Other general water-segmentation, SAR, simulated, crowdsourced ground-camera and automatically labelled repositories surfaced during the search. They do not meet this target without additional qualification. This is not a proof that suitable unpublished or restricted data do not exist.

The reserved Greece/Daniel 2023 candidates remain visually unseen by the model developer. A blind handoff ZIP contains 15 acquisitions, publisher masks, provenance and native-coordinate annotation instructions, with no model output or AI test-road labels. See `results/robust_roads/independent_review_packet.json`. It is ready for an independent qualified reviewer, but none is assigned and no external contact was sent. The user is not asked to certify labels they cannot judge.

`results/robust_roads/new_test_qualification.json` explicitly keeps `qualified_event=null` and `test_inference_allowed=false`. GPU preparation is training-only. Future test qualification must establish event independence, acquisition matching, direct road-label provenance, class support, exclusions and an immutable label/candidate lock before any scoring. Old tests remain frozen.
