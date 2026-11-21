# Reviewer handoff: aerial flooded-road labels

The published AIFloodSense masks identify water, buildings and sky, not roads. Additional road annotation is needed. AI drafts can support exploratory training; independent verification is needed before calling them verified evaluation truth. This tool does not display any model prediction. It never edits earlier experiment labels.

The user has since requested AI assistance because they cannot judge the labels. **They are not expected to complete or certify these annotations themselves.** Eight images now contain partial Codex AI drafts; all are saved as drafts with unchecked human attestations. AI drafts may be used in an explicitly declared weakly supervised training study, while an independent qualified reviewer or an existing verified benchmark is needed for credible test-road ground truth. The instructions below are the handoff for such a reviewer, not a request for the user to guess.

Latest: the completed, conservative AI-v3 development review is stored separately from those initial app drafts. It retains21training and5weak validation images; see [current preparation report](ROBUST_GPU_PREPARATION.md). No AI decision was promoted to human-verified status. A blind Greece test-annotation packet is available for a qualified reviewer, with no model output included.

Open <http://127.0.0.1:8766>. If it is unavailable, run this in PowerShell and keep that window open:

```powershell
& "C:/Users/aravi/OneDrive/Documents/Computer Science/Deep Learning/FP/.venv/Scripts/python.exe" "C:/Users/aravi/OneDrive/Documents/Computer Science/Deep Learning/FP/road_label_review.py"
```

There are 65 training, 17 validation and 15 prospective test images. Take breaks and save drafts; saved decisions persist across restarts. Do not rush uncertain surfaces to meet a quota. The software checks completeness but cannot certify that an annotation is correct.

1. Enter a reviewer ID. Check the image, event metadata and linked original source. Confirm that the acquisition belongs to the named event; note uncertainty or repeated images. A cross-role source/event identity problem must be resolved before training.
2. Trace assessable road surfaces by clicking around their boundary and pressing **Finish polygon** or Enter. Polygons use original acquisition coordinates. Choose **visible clear road**, **visible inundated road**, **unknown/obscured**, or **road support + reviewed water mask**.
3. For mixed road conditions, toggle the publisher water overlay and check its intersection with the road. This intersection is not automatically trusted. Split disagreeing areas into clear/flooded/unknown polygons instead. Unknown polygons override other labels. Contradictory clear/flooded overlaps are rejected.
4. Review assessable road areas across the image, not just obvious water. Include clear-road surfaces under varied lighting where they are assessable. Do not label hidden roads, grass, buildings or rivers without established road support as clear roads. Everything outside polygons remains ignored.
5. Record visibility/identity concerns. Check the two attestations only after doing that work. Choose **Confirm reviewed labels**. Alternatively, **Exclude with reason** when reliable road labels cannot be established. Exclusions must reflect source/label quality, never model performance. You can save incomplete work with **Save draft**.
6. Use the role selector for all three groups. Annotate held-out Greece without looking at model predictions or requesting that difficult examples be removed. Annotation is allowed; fitting, threshold selection and model-developer error analysis of test images are not.
7. After every candidate has a reviewed/excluded decision, use **Finish the annotation stage → Check completeness and freeze labels**. The gate requires positive and clear support in every event and at least five usable test images. If feasibility fails, stop and report the reason. Do not invent roads or weaken label quality to pass.

The freeze records reviewer IDs, original source hashes, decision history and native polygon coordinates. It is immutable through the app. A correction after freezing requires a new documented version; it must never overwrite a published evaluation. Reviewer ID is self-attestation, not verified professional certification. Seek independent adjudication of ambiguous surfaces where possible.

For a synthetic practice example, use `road_label_review.py --demo --port 8767`. That separate store is marked **SYNTHETIC DEMO — NOT TRAINING DATA** and cannot qualify real labels.

Tell Codex when review is complete or if an event cannot supply reliable road labels. No Rutgers password is needed for annotation. The GPU package and new-event evaluation follow only after the label gate and pipeline checks pass.
