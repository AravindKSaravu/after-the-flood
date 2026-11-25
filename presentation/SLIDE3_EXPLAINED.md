# Slide 3, explained simply

## The one-sentence idea

**Slides 1–2 test the models on a new part of the same flood. Slide 3 tests them on new floods entirely.** A real disaster tool will always face a flood it was never trained on, so this is the test that matters most.

"Same Germany-trained models, no retraining" means I took the exact models from slide 2, trained only on Germany, and ran them on new disasters without showing them a single new label.

---

## Left panel: Hurricane Idalia (the success)

- **What it is:** Hurricane Idalia, Florida, 2023. Drone photos. A person looked at each road and labelled it flooded if they could *see water on it*.
- **Size:** 321 roads, 37 flooded. If you checked 20 roads at random you'd find about **2.3** flooded. That is the black tick on each bar.
- **The three bars** (flooded roads found in the first 20 checks):

| Method | Found | What it means |
| --- | --- | --- |
| CNN + classifier | 3 | Barely better than random (1.3×). The slide 2 baseline doesn't carry over. |
| ViT + classifier | 11 | Better encoder, much better (4.8× random). |
| ViT, no labels (CLIP zero-shot) | **15** | Best (6.5× random), and 5× the CNN. |

- **"× random"** = found ÷ 2.3. It shows how much better than guessing each method is.

**Why does "no labels" win here?** The two classifiers learned what flooding looks like in *German satellite photos*. Idalia is *Florida drone photos*: different camera, height, colours and landscape. CLIP's idea of "a flooded road" comes from millions of photos and captions from everywhere, so it isn't tied to Germany.

**Is 15 a lucky pick?** No. The zero-shot setting was chosen on the Germany validation set before Idalia was ever scored, and all 12 zero-shot versions I tried found between 12 and 20.

---

## Right card: Valencia (where it breaks)

- **What it is:** Valencia, Spain, 2024 floods. Satellite photos. Roads were labelled flooded if they fall inside an official **flood map**, which is an outline of the flooded area. Nobody checked whether water is actually visible on each road.
- **Size:** 3,966 locations, 61 flooded. Random finds about **0.3**.
- **Results:** CNN 2, ViT + classifier 1, ViT no labels 0. All tiny.

**Why it breaks:** a vision model can only find what the photo shows. A road can be inside the flood outline but look dry in the photo: the water drained before the photo was taken, trees hide it, or the image is too coarse. So the labels don't match what's visible, and every method struggles.

**Why show a failure?** It's honest, and it's a real finding: **what the labels mean mattered more than which network I used.** Showing where a method stops working is part of good evaluation.

---

## "What I learned" (left box): three lessons

Remember them as **Encoder, Disaster, Labels.**

1. **Encoder:** with few labels, *choosing a better pretrained encoder helps more than fine-tuning.*
   Evidence: fine-tuning the CNN gained nothing (14.67 vs 14.67). Swapping to a frozen ViT went from 15 to 17, and on Idalia from 3 to 11.
2. **Disaster:** *a classifier learns the look of its training disaster.*
   Evidence: the ViT + classifier was the best in Germany (17) but lost to zero-shot on Idalia (11 vs 15).
3. **Labels:** *zero-shot works when the labels mean visible water, and fails when they come from a map.*
   Evidence: zero-shot found 15 on Idalia (labels = visible water) and 0 on Valencia (labels = flood map).

## "What I'd do next" (right box): each one fixes a lesson

| Next step | Fixes which lesson | Why it should work |
| --- | --- | --- |
| **Label about 20 roads from each new disaster** and adapt the classifier | Disaster | The classifier gets a few examples of the new look. In Germany, the ViT needed only 64 labels to match the CNN with 385, so a few labels go far. |
| **Train on many disasters with consistent labels** | Disaster + Labels | The classifier stops memorizing one place, and the labels always mean the same thing. |
| **Make extra flooded-road images with a diffusion model** | Encoder (few labels) | Flooded roads are rare: only 95 in training. Generated examples give the classifier more to learn from. |

Remember the next steps as **Label 20 · Learn many · Generate more.**

---

## 30-second version to say out loud

> "Then the real test: a disaster it never saw. Same Germany models, no retraining, on Hurricane Idalia. Random finds 2, the CNN 3, the transformer with a classifier 11, and with no labels 15, five times the CNN. It breaks on Valencia, because those labels come from a flood map, not visible water. What I learned: encoder over fine-tuning, classifiers learn their disaster, and labels must match the photo. Next: label 20 roads per disaster, train on many disasters, and generate extra flooded images."

## Questions likely on this slide

- **Why didn't you retrain on Idalia?** To test the real situation: the hours right after a new disaster, when there are no labels yet.
- **CNN 2 on Valencia is "6.5× random". Isn't that good?** With random at 0.3, finding 2 vs 0 is too small a number to mean much. I don't claim anything worked on Valencia.
- **What would fix Valencia?** Labels that check visible water on each road, or a few labelled examples from Valencia itself.
- **What's a diffusion model?** A generative model that creates realistic images by learning to remove noise step by step. It could make new flooded-road images to train on.
