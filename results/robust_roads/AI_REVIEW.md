# AI-assisted training-label draft

The user requested Codex annotation assistance and cannot personally judge road boundaries. No user sign-off or expert qualification is claimed.

Codex visually triaged all **65 training candidates** on 11 contact sheets, then inspected **nine training acquisitions at native 1024x768 resolution**. Eight images have partial polygons: 202, 203, 207, 219, 234, 241, 376 and 378. Image 082 was inspected natively but received no target because a small, crowded bridge region was not sufficiently assessable in this pass.

The other 57 training images have no target in this pass. Contact-sheet triage is not complete native pixel annotation, and absence of a polygon means unknown, not clear. No image is automatically excluded on that basis. Polygon interiors avoid ambiguous waterlines, vegetation, buildings and vehicles where practicable. These choices bias the sparse drafts toward assessable surfaces; they are not representative exhaustive masks.

![Sparse AI annotation examples](ai_draft_examples.jpg)

Cyan denotes draft clear-road support and red denotes draft flooded-road support. All unmarked pixels are ignored. Examples retain AIFloodSense source/version attribution; source URLs and original hashes are in the registered inventory. Dataset licence discrepancy and noncommercial usage restrictions are documented in the root study plan.

`ai_training_review.json` records all candidate IDs, inspection resolution, source hashes, exact native polygons, notes and draft pixel counts. `robust_ai_review.py` reproduces the masks and figures. Its optional `--publish-drafts` saves only draft decisions to the annotation app, never reviewed decisions or a human freeze. The target values are 0 clear, 1 flooded, 255 ignore.

No validation/test RGB was opened, no model output was consulted, no new training was started, and all 8,231 historical files still match. These annotations are **AI drafts, not independently verified road truth**. Any training using them must be described as AI-assisted/weakly supervised. A test scored against labels created by the same AI is not independent validation of annotation correctness or operational safety. Existing human-only review gates are preserved.
