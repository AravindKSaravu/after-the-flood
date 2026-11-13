# Louisiana East shortlist review

Both top-20 lists shared 15 segments, including nine labeled flooded. The five slots that differed produced three flooded hits for the revised paired model and two for the original post-event model.

| Flooded segment | Tile | Post-event rank | Revised paired rank | Shortlisted by |
| --- | --- | ---: | ---: | --- |
| way/847378419 | 2_20_55 | 31 | 12 | Revised paired |
| way/847378306 | 2_19_62 | 29 | 13 | Revised paired |
| way/847378115 | 0_21_20 | 23 | 19 | Revised paired |
| way/847390317 | 0_18_16 | 7 | 26 | Original post-event |
| way/847378377 | 2_16_50 | 20 | 22 | Original post-event |

## Where pairing helped

- **way/847378419.** Before the flood, the road is visible between lawns and houses. Afterward, the marked corridor and surrounding lots merge into a mottled gray-green surface.
- **way/847378306.** A distinct light-colored junction in the before image is difficult to trace in the comparatively uniform after image. The earlier view makes the loss of the road outline apparent.
- **way/847378115.** The pale road bend visible before becomes difficult to follow against dark green and pale mottled surroundings. The paired rank moved it four places, enough to cross the cutoff.

## Where pairing struggled

- **way/847390317.** The before image has a light strip along the marked segment. Afterward it blends into darker terrain. The surrounding ground also changes, making the marked corridor hard to distinguish.
- **way/847378377.** A straight road visible before is difficult to trace after. The paired model ranked it 22nd, two slots outside the budget.
- The paired model also added two unflooded segments. **way/847378616** rose from 76th to 9th as much of the field around the marked line changed tone. **way/847390310** rose from 77th to 16th as the pale strip lost contrast against the surrounding green. The paired model also dropped three unflooded segments that the post-event model had shortlisted.

The yellow overlay shows the published road geometry. The panels show each road's strongest adjusted corridor-change crop and, when different, the middle crop in the saved window order. These are illustrative views. The ranking used the full crop set. The imagery suggests where a comparison between dates may help or confuse the model. It cannot isolate the features that caused a score.

[Paired-only crop sheet](paired_only.png) · [Post-event-only crop sheet](post_only.png) · [Ranks and frozen file hashes](audit.json)

From the project folder, regenerate with `python louisiana_review.py` in the project environment. The script reads the original archive and saved rankings, then writes only to this review folder.
