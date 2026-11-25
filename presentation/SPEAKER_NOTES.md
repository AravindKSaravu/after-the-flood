# After the Flood: what to say, and how to answer questions

Total: **about 2½ minutes of talking plus a 30-second demo** (slide 1 ≈ 55 s, slide 2 ≈ 45 s, slide 3 ≈ 45 s, demo ≈ 30 s).
Deck: https://claude.ai/artifact/WfNv7rSsKtibeBLGgLVadk · Demo: https://claude.ai/artifact/5CzfTd9MHRABcmedVuN4au (backup: `presentation/demo/demo.html`)
The same script is in each slide's speaker notes. For a plain explanation of slide 3, see `SLIDE3_EXPLAINED.md`.

---

## The script

### Slide 1 (≈ 55 s)

> After a flood, responders get aerial photos within hours, but they can only check a few roads. So I asked: **can deep learning rank every road by how likely it is flooded, so the first 20 checks find as many flooded roads as possible?**
>
> I used SpaceNet 8, the 2021 Germany floods, where every road is labelled flooded or dry. I split it **by region**: train in the west, validation in the centre, test in the east. So the test is a place the model has never seen.
>
> The model has four steps. Cut small crops along each road. A **frozen, pretrained encoder**, a CNN or a Vision Transformer, turns each crop into a vector. A small classifier turns that into a flood score. Or, with **no labels at all**, CLIP compares the image with the text "a flooded road." Then rank the roads and check the top 20.

### Slide 2 (≈ 45 s)

> On the held-out test, 233 roads with 84 flooded, the score is: **of the 20 roads each method picks, how many are really flooded?**
>
> Random checking finds about 7. The CNN finds 15. A **Vision Transformer with the same classifier finds 17**, and all six I tried scored 16 to 19. Even with no labels, CLIP finds 11.
>
> I also tested design choices. Fine-tuning the CNN didn't help with so few labels. A bigger classifier overfit. The before-flood photo hurt. And the transformer needed only 64 labels to match the CNN.

### Slide 3 (≈ 45 s)

> Then the real test: a disaster it never saw. I ran the **same Germany models, with no retraining, on Hurricane Idalia** in Florida. Random finds 2. The CNN finds 3. The transformer with a classifier finds 11, and with **no labels, 15**: five times the CNN.
>
> It breaks on Valencia, where the labels come from a flood map, not visible water.
>
> **What I learned:** a better pretrained encoder helps more than fine-tuning; a classifier learns its training disaster; and labels must match what the photo shows. **Next:** label about 20 roads per new disaster, train on many disasters, and make extra flooded images with a diffusion model.

### Demo (≈ 30 s)

1. Open the link in slide 3's footer. It starts on Hurricane Idalia with **CNN + classifier**.
2. Press **Analyze roads**: "It crops the roads, encodes them, scores them and ranks them." Result: **3 of 20**.
3. Click **ViT, no labels**, then **Analyze roads**: "No labels, just the text 'a flooded road'." Result: **15 of 20**.
4. Close with: "Same hurricane, same 20 checks: 3 versus 15."

*Short on time? Press "Skip to results."*

---

## Questions you may get, with short answers

### About the task and data

**Why rank roads instead of just classifying flooded / not flooded?**
An analyst has a fixed budget, like 20 checks. A ranking tells them what to check first, and "how many of the top 20 are flooded" directly measures how useful that is. It also avoids picking a probability threshold.

**What does "precision at 20" mean? What is AP?**
Precision at 20 is the number of flooded roads in the first 20, divided by 20. AP (average precision) summarizes how good the whole ranking is, not just the top 20. The CNN scores 0.67 and the transformers about 0.79.

**Why split by region and not randomly?**
Neighbouring roads share the same image tiles and look alike. A random split would put near-copies in train and test, and the score would look better than it really is. A regional split tests whether the model works on a new place.

**How much data?**
825 labelled Germany roads: 385 train, 207 validation, 233 test, with about 7 crops per road. Then 321 roads in Idalia and 3,966 locations in Valencia for testing only.

**Most roads are dry. Isn't that a problem?**
Yes, about a third are flooded in the test set. That's why I compare against **random checking**. Random finds 7.2 of 20 in Germany, so 17 is meaningful. A ranking metric isn't fooled by imbalance the way plain accuracy is.

### About the model

**What is an embedding / vector?**
A list of 512 to 768 numbers the network produces for an image. Similar-looking images get similar vectors, so a simple classifier can separate flooded from dry using those numbers.

**What is transfer learning and why use it?**
I reuse a network already trained on millions of images and only train a small classifier on top. With only 385 labelled roads, training a big network from scratch would overfit.

**Why freeze the encoder instead of fine-tuning?**
I tested it. Fine-tuning the CNN's last blocks on the GPU scored the same as frozen (14.67 vs 14.67 of 20 on validation). With so few labels, fine-tuning only adds risk. Swapping in a better frozen encoder (a ViT) gained more: 15 → 17 on test.

**What's the difference between a CNN and a Vision Transformer?**
A CNN looks at small local patterns with convolution filters and builds up from there. A Vision Transformer cuts the image into patches, treats them like words, and uses **self-attention** so every patch can look at every other patch. CLIP and DINOv2 are transformers trained on far more, and more varied, data, which is why they did better here.

**What is CLIP, and how does "zero-shot" work?**
CLIP was trained on hundreds of millions of image–caption pairs to put matching images and text close together. So I can turn the sentence "a flooded road" into a vector and measure how similar each road photo is to it, compared with "a dry road." No flood labels are needed.

**What do the similarity numbers in the demo mean (like 0.307 vs 0.276)?**
They're cosine similarities between the road's image vector and each sentence's vector. CLIP values are usually around 0.2–0.35, so what matters is the **difference**: more similar to "flooded" than to "dry" means a higher rank.

**What classifier did you use?**
Logistic regression on the vector, after reducing it to 64 numbers with PCA. It's simple on purpose: with 385 examples, simpler generalizes better. A bigger MLP did worse.

**Why MobileNetV3 as the baseline?**
It's a small, fast, ImageNet-pretrained CNN, a standard transfer-learning baseline that runs on a laptop.

**Why average the crops per road?**
The label belongs to the whole road, and one crop can be blocked by trees or show a dry part. Averaging gives a steadier score per road.

**What is the ensemble?**
Each of the 8 encoders ranks the roads; I average their rank positions. It was strong in Germany but uneven on new disasters.

**Why did adding the before-flood image hurt?**
Before and after photos differ in lighting, season, angle and resolution. The model picked up those changes instead of water.

**What are RemoteCLIP and DINOv2?**
RemoteCLIP is CLIP further trained on satellite-image captions. It's good with labels, weak at zero-shot, because its captions rarely mention floods. DINOv2 is a transformer trained without any text (self-supervised), and it also reached 19 of 20.

**Where did you train it?**
Encoder features and the fine-tuning test ran on a Rutgers iLab GPU (NVIDIA RTX A4500), in PyTorch. The small classifiers train in seconds on a laptop.

### About the evaluation

**How do you know 17 isn't luck?**
I chose the model on the **validation** region and scored the test set only once. Averaging all transformers raised AP from 0.67 to 0.79, and a bootstrap test (resampling the test roads 2,000 times) showed that gain is real. I also tested on two completely new disasters.

**Why is the headline 17 and not 19?**
19 was the best on the test set, but choosing the winner by test score is cheating. 17 is the model I picked on validation **before** looking at the test.

**Why does zero-shot beat the trained model on Idalia?**
The trained classifier learned what flooded roads look like in **German satellite images**. Idalia is Florida drone footage. "A flooded road" is a general idea CLIP learned from millions of captions, so it carries over better.

**Why does everything struggle on Valencia?**
Its "flooded" labels come from a flood-extent map, not from water visible on the road. If the water isn't visible in the photo, a vision model can't see it.

**Would this work in real life?**
It's an **inspection aid**: it suggests where to look, and a person checks. On new disasters, results depend on how labels are made. That's why my next step is labelling about 20 roads per new disaster.

### About the demo

**Is the demo running the model live?**
It replays the model's real saved scores for every road, step by step. The model itself ran on the GPU. So the numbers in the demo match the test results exactly.

**What does each picture show?**
One road: a crop of the after-flood photo. The border is the true answer (blue = flooded, grey = dry), which the model never saw.

### Big-picture

**What was the hardest part?**
Making the test honest: a regional split, choosing on validation, and testing on new disasters. Also learning that a model can look great on one disaster and fail on another.

**What would you do with more time?**
Label about 20 roads from each new disaster to adapt, train on many disasters with consistent labels, and use a **diffusion model** to generate extra flooded-road images, since real flooded examples are rare.

**What's new here beyond a tutorial?**
Comparing CNN features against vision-language transformers for flood triage, zero-shot ranking from a text prompt, and testing transfer to two unseen disasters with a failure analysis.

**Did you use AI tools?**
The course expects it. If asked: "I used an AI coding assistant to help write and debug code. I designed the experiments, checked every result, and can explain each part."

---

## Numbers to remember

| | Value |
| --- | --- |
| Germany test | 233 roads, 84 flooded; random 7.2 of 20 |
| Pixel-change rule / CNN / ViT + classifier / ViT no labels | 4 / 15 / 17 / 11 of 20 |
| Six ViTs with a classifier | 16–19 of 20 |
| AP | CNN 0.67 → average of ViTs 0.79 |
| Labels needed | ViT with 64 roads ≈ CNN with 385 |
| Fine-tune vs frozen CNN | 14.67 vs 14.67 of 20 |
| Idalia (321 roads, 37 flooded, random 2.3) | CNN 3, ViT + classifier 11, ViT no labels 15 |
| Valencia (3,966 locations, 61 flooded, random 0.3) | CNN 2, ViT + classifier 1, ViT no labels 0 |
| Crops | 128×128 px, about 7 per road; 1,005 crops in Idalia |
| GPU | Rutgers iLab NVIDIA RTX A4500 |
