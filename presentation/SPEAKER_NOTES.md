# After the Flood: what to say, and how to answer questions

Total target: **about 3½ minutes** (slide 1 ≈ 60 s, slide 2 ≈ 55 s, slide 3 ≈ 45 s, demo ≈ 40 s).
Deck: https://claude.ai/artifact/WfNv7rSsKtibeBLGgLVadk · Demo: https://claude.ai/artifact/5CzfTd9MHRABcmedVuN4au (backup: `presentation/demo/demo.html`)

---

## The script

### Slide 1: the problem and the model (≈ 60 s)

> After a flood, emergency teams get aerial images within hours, but an analyst can only send people to check a handful of roads. So my question was: **can deep learning rank every road by how likely it is flooded, so the first 20 checks find as many flooded roads as possible?** It helps a person decide where to look. It doesn't plan rescue routes.
>
> **Data:** I used SpaceNet 8, the 2021 Germany floods. Every road is labelled flooded or dry. I split it **by region**: train in the west, validation in the centre, and a test set in the east that the model never sees. That makes the test honest, because neighbouring roads look alike.
>
> **The model has four steps.** One: cut small 128-pixel crops of the after-flood image along each road. Two: a **pretrained encoder**, either a CNN or a Vision Transformer, turns each crop into a vector of numbers that describes what's in it. I keep it frozen; this is transfer learning. Three: a small classifier trained on 385 roads turns that vector into a flood score. Or, with **zero labels**, CLIP compares the image with the sentence "a flooded road." Four: rank all the roads and count how many of the top 20 are really flooded.

### Slide 2: results (≈ 55 s)

> This is the held-out test: 233 roads in a region the model never saw, 84 of them flooded. The score is simple: **of the 20 roads each method says to check, how many were really flooded?**
>
> Random checking finds about 7. A classic pixel-change rule finds only 4. The CNN with a trained classifier finds 15. A **Vision Transformer with the same classifier finds 17**, and all six transformers I tried scored between 16 and 19. Even with **no labels**, CLIP finds 11, just from the text "a flooded road."
>
> I also tested a few design choices. Fine-tuning the CNN didn't help, because 385 labels is too few. A bigger MLP classifier overfit. Adding the before-flood photo actually hurt, because light and season change more than water does. And the transformer needed only 64 labels to match the CNN.

### Slide 3: new disasters (≈ 45 s)

> A disaster tool has to work on a disaster it has never seen, so I ran the **same Germany-trained models, with no retraining, on Hurricane Idalia in Florida.** Random finds about 2. The CNN finds 3, barely better. The transformer with a classifier finds 11. And the transformer with **no labels finds 15**, five times the CNN.
>
> Where it breaks is Valencia. There the labels come from a flood map, not from water you can see, so a vision model can't find what isn't visible.
>
> **What I learned:** with few labels, a pretrained encoder plus a small classifier beats fine-tuning; a classifier learns the look of its training disaster; and whether the labels match what the image shows mattered more than the network. **Next**, I'd label about 20 roads per new disaster, train on many disasters, and use a diffusion model to create extra flooded-road images.
>
> Let me show you the demo.

### Demo (≈ 40 s)

1. Open the demo (link in slide 3's footer). It starts on **Hurricane Idalia**, model **CNN + classifier**.
2. Press **Analyze roads**. Narrate while the steps light up:
   > It cuts the drone image into 1,005 road crops, the CNN turns each into a vector, the classifier scores all 321 roads, and it ranks them.

   Result: **3 of 20.**
   > Here are the 20 roads it says to check. Grey means dry: mostly the wrong roads.
3. Click **ViT, no labels**, then **Analyze roads** again. During step 3, point at a sample:
   > No labels at all. CLIP compares each road with "a flooded road" versus "a dry road." This one is more similar to flooded, so it ranks number 1.

   Result: **15 of 20**, and the grid fills with flooded roads.
4. Close with:
   > Same hurricane, same budget of 20 checks: 3 flooded roads versus 15.

*Short on time? Use "Skip to results." Optional: untick "Show the true answers" and let the class guess first.*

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
I tested it. Fine-tuning the CNN's last blocks on the GPU scored the same as frozen (14.67 vs 14.67 of 20 on validation). With so few labels, fine-tuning only adds risk.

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
