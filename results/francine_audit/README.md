# Why Francine flooded-road pixels were missed

This audit finds weak cross-event discrimination, limited positive training diversity, and unresolved target/visibility disagreements. It does not identify one causal failure or establish that labels alone explain the result. All evaluations remain frozen.

![Three illustrative saved-prediction errors](overview.jpg)

## Evidence from the frozen outputs

- **84.8% of flooded-labelled pixels were missed by all three tuned models**; 80.1% were missed by all six models. This is a shared transfer failure, not just one unlucky seed.
- **74.0%** of flooded-labelled pixels scored below 0.05; **85.8%** scored below 0.50 (three-seed means from saved histograms). Thus most misses are not simply just below the high 0.80/0.85 cutoffs. These are descriptive score fractions, not a newly selected threshold or revised evaluation.
- Score ordering also transfers weakly: the post-hoc binned pairwise concordances are 0.590, 0.605 and 0.649 for  tuned 2026/2027/2028 (random ordering 0.5). A conservative bound allowing any order inside the saved bins is 0.556–0.657 across these models. This is a histogram-derived audit diagnostic, not an additional registered model-selection metric; the bound is not a confidence interval. It supports investigating discrimination as well as calibration.
- Tuned 2026 misses all flooded pixels in 180/243 positive images. Corresponding counts for the other seeds are [176, 117]. Per-model ten largest misses contain about 15% of false-negative pixels, so a few examples do not explain the entire collapse.
- Flood-labelled interiors more than 8 native pixels from the boundary still have only **9.6% mean recall** versus 7.7% at the boundary. Away from the four-tile stitching seam, recall is 9.5%. Only 6.7% of positive pixels lie within 16 pixels of the seam. Boundary/resizing effects may contribute but do not explain the bulk of interior misses.
- **98.5% of false-positive pixels are in images with no flooded-road labels**. The largest examples are dark/obscured corridors. Attribution to shadows is a visual hypothesis, not a measured causal effect.

![Saved score and spatial error diagnostics](diagnostics.png)

## Training support is smaller than the patch count suggests

| Development source | Retained crops | Flood-positive crops | Groups containing positives | Positive share of known pixels before balanced sampling |
| --- | ---: | ---: | ---: | ---: |
|Hurricane Harvey 2017|883|462|1|46.89%|
|Jiujiang flood 2022|3980|185|26|3.35%|

Harvey groups are orthomosaic scenes; Jiujiang groups are original-frame filename groups. Neither is a count of independent geographic roads. Both sources together represent only two training flood events. The sampler already balances events and positive-containing versus clear crops; this repeats the limited positive pool rather than creating new event diversity. Pixel counts above are before that sampling and do not directly describe optimizer minibatch prevalence.

## What the images show

Cases 01/02/08/09 show road-aligned masks, so these views do not suggest a uniform coordinate shift. Some flood-labelled areas include clearly exposed pavement and cars, while others have visible water/glint or localized brown water. The publisher defines flooded roads as partially or entirely water-covered **segments**; that is not necessarily a precise visible-water mask. Cases 03–05 include clear-labelled corridors where the surface cannot be confidently seen. Label semantics and visibility need independent adjudication. No mask has been corrected here.

The arrays are ordinary L-mode 0–11 class-index masks, not RGB palettes. IDs 3/4 follow the pinned publisher card; all 14 RGB samples match the original pre-inference SHA256 digests. This rules out a new audit download/decoding mix-up in those samples, not undocumented publisher mistakes.

|Case|Image ID|Why selected|Tuned recall|False-alarm pixels|Visual observation|
|---|---|---|---:|---:|---|
|[01](examples/case-01.jpg)|img_dir/train/00725.png|Largest missed flooded-pixel counts, tuned 2026|0.0%|0|Flooded publisher polygon covers exposed asphalt, lane markings, cars and a side access. Tuned 2026 marks all 279,097 road-labelled pixels clear. Strong label-policy/visible-surface disagreement; shallow water or segment-level context cannot be adjudicated from this review.|
|[02](examples/case-02.jpg)|img_dir/train/00259.png|Largest missed flooded-pixel counts, tuned 2026|9.3%|0|Dark water or wet appearance is visible along portions of the road and side access; other pavement and markings remain visible. Tuned 2026 hits 9.3% of flood-labelled pixels, frozen 2026 more. This includes a genuine visible-water detection difficulty alongside broad segment labels.|
|[03](examples/case-03.jpg)|img_dir/train/01764.png|Largest false-alarm pixel counts on clear-only images, tuned 2026|n/a|132,887|Broad clear-road-labelled corridor crosses very dark canopy/shadow; much of the road surface cannot be confirmed visually. Both models flag most of this support. Darkness/water/shadow confusion is plausible; attribution is not proved and the label/visibility needs independent review.|
|[04](examples/case-04.jpg)|img_dir/train/01821.png|Largest false-alarm pixel counts on clear-only images, tuned 2026|n/a|131,037|Clear-road-labelled diagonal corridor crosses grass, tracks and shadow. The model flags large portions. Road identity and unobscured surface are uncertain; this is not evidence for silently changing the clear label.|
|[05](examples/case-05.jpg)|img_dir/train/02386.png|Largest false-alarm pixel counts on clear-only images, tuned 2026|n/a|122,714|Another dark canopy corridor labelled clear produces a large false alarm. Its appearance resembles case 03; these crops cannot be counted as independent geographic road failures.|
|[06](examples/case-06.jpg)|img_dir/train/00907.png|Largest flooded-pixel gains over matched frozen 2026|43.3%|0|A narrow dark or muddy wedge at the right end of an otherwise light unpaved road is labelled flooded. Tuned 2026 captures 43.3%, a modest localized gain over the frozen control, but still misses most of that small labelled region.|
|[07](examples/case-07.jpg)|img_dir/train/01519.png|Largest flooded-pixel gains over matched frozen 2026|4.7%|0|Road/access next to buildings and a vehicle is extremely dark. Tuned 2026 improves slightly but recalls only 4.7% of flooded-labelled pixels. RGB alone cannot reliably distinguish all water, shadow and exposed dark surface here.|
|[08](examples/case-08.jpg)|img_dir/train/00461.png|Largest flooded-pixel losses versus matched frozen 2026|34.3%|0|Strong water glint runs along the paved-road edge and an access road appears wet. Tuned 2026 misses large parts; the frozen control catches more. Partial exposure and visible pavement coexist within the flooded polygon.|
|[09](examples/case-09.jpg)|img_dir/train/01154.png|Largest flooded-pixel losses versus matched frozen 2026|59.2%|0|Water glint and dark inundated-looking road margins are visible beside the lane markings. Tuned 2026 recalls 59.2%; frozen 2026recalls most of the labelled strip. Fine-tuning loses visible-water detections, so label ambiguity is not the sole explanation.|
|[10](examples/case-10.jpg)|img_dir/train/01035.png|Large true-positive example, tuned 2026|93.2%|0|Strongly reflective roadside water is detected well: tuned 2026recall 93.2%. This illustrates success on a conspicuous appearance cue, not uniformly good transfer.|
|[11](examples/case-11.jpg)|img_dir/val/00784.png|Fixed-hash sample among positive images, independent of model score|0.0%|0|A localized brown water-like patch at the entrance to a driveway is labelled flooded; the main paved road is labelled clear. Both models miss the entire positive area. This is a clear localized visual miss at a road/access transition.|
|[12](examples/case-12.jpg)|img_dir/train/00249.png|Fixed-hash sample among positive images, independent of model score|0.0%|0|Main road is labelled clear while a shadowed access strip is labelled flooded. Both models miss the access. The dark region and its surroundings make visual adjudication uncertain.|
|[13](examples/case-13.jpg)|img_dir/train/01587.png|Fixed-hash sample among positive images, independent of model score|0.0%|0|Only a small road strip at the top of a dark residential scene is labelled flooded. Both models miss it; broad scene darkness alone does not ensure a high flood score.|
|[14](examples/case-14.jpg)|img_dir/train/02421.png|Fixed-hash sample among positive images, independent of model score|9.8%|0|Dark road/access strips near vehicles, boats and structures are labelled flooded. Both methods find scattered patches while missing most of the area. Surface visibility and partial water exposure require review.|

These are Codex visual observations, not independently adjudicated flood truth. Extreme-error examples are intentionally selected, while four additional positive images use a fixed hash independent of scores. Seed 2026 is the fixed representative, not a test-selected winner. The public train/val directory names are not this project’s split: the whole Francine event remained held out.

## Fix next, in priority order

1. **Define and review the target on development data.** Separate visible water on pavement, partially flood-affected road segments, and obscured/uncertain road support. Have independent reviewers inspect masks with acquisition RGB, record disagreements, and confirm released integer-class definitions. Freeze Francine unchanged; do not train or recalibrate on its audit cases.
2. **Add genuinely new flooded-road scenes/events.** The 185 Jiujiang positive patches come from 26 frame groups, and every Harvey-positive crop comes from one orthomosaic group. Prioritize verified inundated roads, partial flooding, reflective water, shaded but clear roads and obscured corridors across new events. More clear crops or repeated epochs do not resolve this narrow positive support.
3. **Use more independent-event validation to test score transfer.** Ian/Laura recall constraints did not transfer to Francine. Run event-held-out development folds, inspect per-event precision/recall and reliability, and freeze calibration/thresholds before another untouched event. Do not optimize a threshold on Francine; the saved score distribution shows low-scored positives are the main issue.
4. **Then compare resolution, decoder and backbone under matched controls.** Inputs compress 512 native pixels to 256 and the finest decoder features have an 8-input-pixel stride (about 16 native pixels), while the physical GSD is unknown. Test higher-resolution/stride 4 decoding and scale normalization on development data, followed by a matched stronger-encoder control. Interiors already fail badly, so compute/backbone capacity is not established as the dominant limitation.

No new training, inference, probability scoring, threshold selection or labels were produced by this audit. Every figure reconstructs the frozen native binary predictions. Quantitative diagnostics scan all 3,750 native masks and reproduce all six original confusion matrices. The new slices are post-test descriptions, not new benchmarks or causal experiments. No uncertainty intervals treat correlated pixels as independent samples.

Verification: [preservation](preservation.json), [protected file references](inputs_before.json), [native counts](native_pixel_diagnostics.json), [image/score summaries](image_and_score_diagnostics.json), [source checksums](image_sources.json), [review notes](visual_review.json).

Source provenance: [pinned FWISD dataset card](https://huggingface.co/datasets/kevinxue112/FWISD/blob/dc0bf1936e218b84363ae4edc068f0909e138a9b/README.md). Card class 3 is Road-Passable; 4 is Road-Flooded. Its reviewer claims are publisher documentation, not independent validation by this audit. The data are CC-BY-NC4.0; examples are attributed to FWISD/NOAA as identified by the provider.
