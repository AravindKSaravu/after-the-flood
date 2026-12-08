# Content of the final report. Inline **bold** and *italic* are supported.
# Block types: ('h1', text) ('h2', text) ('p', text) ('bullets', [..]) ('numbered', [..]) ('code', text)
#              ('fig', file, caption, width_in) ('table', caption, header, rows) ('eq', text)
# Every number below is copied from the frozen result files listed in Appendix A.

TITLE = 'After the Flood: Ranking Roads for Flood Inspection with Trained CNNs and Pretrained Vision Transformers'
AUTHOR = 'Aravind Saravu'
META = 'Deep Learning, Fall 2026 · Rutgers University · December 7, 2026'

ABSTRACT = (
    "After a flood, aerial images arrive quickly, but the people reviewing them can only check a handful of roads. "
    "I framed this as a ranking problem: order every known road so that an analyst's first 20 checks find as many "
    "flooded roads as possible. I attacked it along two tracks. In the first, I trained convolutional networks "
    "end-to-end on a Rutgers iLab GPU: a fine-tuned MobileNetV3 with a neural head, auxiliary pre-training on 6,492 "
    "FloodNet road patches, a road-focused network that pools features under the known road geometry, a "
    "multiple-instance model with a pairwise ranking loss, and a road-pixel segmentation decoder, giving 37 trained "
    "checkpoints over three seeds each. In the second, I compared six frozen Vision Transformers (CLIP, SigLIP, "
    "RemoteCLIP, DINOv2) with linear classifiers and CLIP zero-shot prompts. On a held-out German region (233 roads, "
    "84 flooded), the CNN found 15 flooded roads in 20 checks and the validation-selected ViT found 17 (all six ViTs: "
    "16–19), with about 6× fewer labels needed. Tested on unseen disasters without retraining, results depended on "
    "the labels: on Hurricane Idalia the CNN found 3 of 20 while CLIP zero-shot found 15, and on Valencia every "
    "Germany-only model found at most 7 (covering two or three distinct roads) until a road-focused network trained "
    "on three events with matching extent-style labels found 18–19. Fine-tuning versus freezing, verified with matched controls, made no "
    "difference; the encoder's pretraining, road geometry and label semantics did."
)

BLOCKS = [
    ('h1', '1. Introduction and motivation'),
    ('p', "When a flood hits, emergency mapping teams usually have aerial or satellite images within a day. The images "
          "are not the bottleneck. Attention is. An analyst can only look closely at a small number of roads, or send "
          "someone to check them, and in the first hours nobody knows which roads matter. I wanted to find out whether "
          "deep learning could help decide where to look first."),
    ('p', "I treat this as a **ranking** problem rather than plain classification. A flooded/dry classifier needs a "
          "threshold, and with imbalanced data a threshold that looks fine on paper can still put the wrong roads at the "
          "top of the list. A ranking matches how the tool would actually be used: sort every road by a flood score and "
          "check from the top until the budget runs out. I fixed that budget at 20 checks, so the main question became "
          "easy to state: *of the 20 roads a method tells you to check, how many are really flooded?* The scope is an "
          "inspection aid. It does not decide whether a road is safe to drive, plan routes or replace a human check."),
    ('p', "The project ran in two tracks, and the order matters for the story:"),
    ('bullets', [
        "**Track A: trained CNNs (GPU).** I started with an ImageNet MobileNetV3 and trained progressively more "
        "specialised networks on the Rutgers iLab GPU: end-to-end fine-tuning, auxiliary pre-training on extra flood "
        "data, a road-geometry-aware network trained on several disasters, a multiple-instance model with a ranking "
        "loss, and a dense road-pixel segmentation model. Every comparison has a matched control and three seeds.",
        "**Track B: frozen foundation models.** When Track A showed that updating the CNN's weights gave no reliable "
        "gain, I tested whether better *pretrained* features help instead, comparing six Vision Transformers with "
        "linear classifiers and zero-shot text prompts."]),
    ('p', "Both tracks were then tested on disasters the models had never seen. That test, more than anything on the "
          "validation set, is what shaped my conclusions."),
    ('p', "My contributions are:"),
    ('bullets', [
        "A road-level ranking benchmark on SpaceNet 8 with a region-based split and a fixed 20-check budget.",
        "Five trained network designs (37 checkpoints) with matched frozen/global controls, including a road-geometry "
        "pooling network, a top-2 multiple-instance model with a pairwise ranking loss, and a BCE+Dice segmentation "
        "decoder.",
        "A controlled comparison of one CNN and six ViT encoders under the same crops, classifier and evaluation, plus "
        "zero-shot ranking from CLIP text prompts, with ablations on fine-tuning, classifier size, before/after input, "
        "model size, prompts and label count.",
        "Transfer tests on unseen disasters (Idalia, Michael, Valencia, Brazil, Francine), analysed in terms of what each "
        "dataset's labels actually mean."]),

    ('h1', '2. Problem setup and metrics'),
    ('p', "Each area has a set of known roads. A model gives every road a score s(r), the roads are sorted, and the "
          "analyst checks the first 20. I use:"),
    ('bullets', [
        "**Flooded roads in the first 20** (hits@20; precision@20 = hits / 20). The main number, because it is exactly "
        "what the analyst experiences.",
        "**Average precision (AP)** over the full ranked list, AP = Σₖ P(k)·Δrecall(k). Less noisy than a count out "
        "of 20, so I use it to select models on validation and to run significance tests.",
        "**Random baseline**: E[hits] = 20 × (flooded / all). The flooded share differs hugely between datasets (36% "
        "in the German test region, 11.5% in Idalia, 1.5% in Valencia), so every result is shown next to it.",
        "For segmentation: pixel precision, recall and IoU = TP / (TP + FP + FN), computed only on labelled road "
        "pixels. Plain accuracy is useless here: predicting \"all clear\" scores 93.5% accuracy on Francine while "
        "detecting nothing."]),

    ('h1', '3. Data'),
    ('h2', '3.1 SpaceNet 8 (training and main test)'),
    ('p', "SpaceNet 8 covers the July 2021 floods in western Germany: high-resolution pre- and post-event imagery and "
          "road geometry, with each road segment labelled flooded or not. Each labelled segment is one item to rank."),
    ('p', "**Splitting by region.** Neighbouring roads share image tiles, lighting and flood conditions, so a random "
          "split would leak near-duplicates into the test set. I split by longitude into west (train), centre "
          "(validation) and east (test), and dropped boundary tiles and any road whose source identity crossed bands."),
    ('table', 'Table 1. Germany split. Each road has about 7 crops of 128 × 128 pixels.',
     ['Split', 'Region', 'Roads', 'Flooded', 'Crops'],
     [['Train', 'West', '385', '95', '2,710'],
      ['Validation', 'Centre', '207', '43', '1,523'],
      ['Test', 'East', '233', '84', '1,850']]),
    ('p', "The training set is small: 385 roads, only 95 flooded, from 225 distinct source roads. That one fact drove "
          "most of my design choices."),
    ('h2', '3.2 Extra training data for the trained networks'),
    ('bullets', [
        "**FloodNet** (Hurricane Harvey drone imagery with flooded/non-flooded road masks). From 850 of the 1,445 "
        "official training images I extracted 6,492 road patches (1,249 flooded, 5,243 not) on a 256-pixel grid, "
        "requiring ≥ 8% road pixels and ≥ 90% label agreement, resized to 128 pixels.",
        "**Multi-event road data** (CRASAR drone imagery with human road annotations, and Inundation2Depth reviewed "
        "flood-extent maps). The first multi-event model trained on Germany + Harvey + Laura (1,541 segments, 379 "
        "positive, 4,602 crops). The expanded model trained on Germany + Harvey + Matthew (2,037 segments, 1,037 "
        "positive, 26,610 crops) and selected checkpoints on Ian + Laura (17,364 segments, 255 positive)."]),
    ('h2', '3.3 Test-only events'),
    ('table', 'Table 2. Events used only for testing. Nothing was trained, tuned or selected on them. *One location per distinct road.',
     ['Event', 'Imagery', 'What "flooded" means', 'Candidates (flooded)', 'Random 20'],
     [['Hurricane Idalia 2023, Florida', 'Drone', 'Road crosses a human-drawn flooding polygon', '321 (37)', '2.3'],
      ['Hurricane Michael 2018, Florida', 'Drone', 'Human road annotation', '282 (6)', '0.43'],
      ['Valencia 2024, Spain', 'GeoEye-1 satellite', 'Inside the Copernicus EMS flood-extent map', '3,966 (61)', '0.31'],
      ['Louisiana East (SpaceNet 8)', 'Satellite', 'SpaceNet road label', '2,704 (558)', '4.1'],
      ['Brazil 2024', 'Satellite', 'Model-assisted extent map, 8.5 h after the photo', '2,747 (1,471 roads)', '2.16*'],
      ['Hurricane Francine 2024', 'Drone', 'Road-pixel flood masks (segmentation)', '3,750 images', '—']]),
    ('fig', 'fig2_examples.png', 'Figure 1. Example road crops from the Idalia drone imagery. Blue border: labelled flooded; '
            'grey: dry. Labels are never model inputs.', 6.0),

    ('h1', '4. Approach'),
    ('fig', 'fig1_pipeline.png', 'Figure 2. The shared pipeline: crops along each road → encoder → per-road flood score → '
            'ranked list. Track A trains the encoder and head end-to-end; Track B freezes a pretrained encoder.', 6.5),
    ('h2', '4.1 Track A: trained networks'),
    ('p', "All Track A networks use the ImageNet MobileNetV3-Small backbone in PyTorch. I unfreeze only its last three "
          "inverted-residual blocks and keep BatchNorm statistics frozen, because with 385 roads the running statistics "
          "would otherwise be re-estimated from tiny, unrepresentative batches. The matched *frozen control* trains the "
          "identical head with every encoder weight fixed, so any difference can be attributed to updating the encoder."),
    ('p', "**A1. Fine-tuned post-event network.** Each 128-pixel crop goes through the encoder, global average pooling "
          "gives a 576-d vector, and a small head maps it to one logit. At test time I average the logits of all crops "
          "of a road. Training samples one random crop per road per step, with horizontal flips, ±15% brightness and "
          "Gaussian blur (p = 0.2). 681,633 of 964,001 parameters are trainable (36,993 in the frozen control)."),
    ('code', "self.encoder = mobilenet_v3_small(weights=IMAGENET1K_V1).features\n"
             "for block in self.encoder[-3:]:            # unfreeze the last three blocks only\n"
             "    for p in block.parameters(): p.requires_grad = True\n"
             "self.project = nn.Linear(576, 64)\n"
             "self.head = nn.Sequential(nn.ReLU(), nn.Dropout(.2), nn.Linear(64, 1))\n"
             "optimizer = AdamW([{'params': encoder, 'lr': 1e-5}, {'params': head, 'lr': 1e-3}], weight_decay=1e-3)\n"
             "criterion = nn.BCEWithLogitsLoss()"),
    ('p', "**A2. Paired before/after network.** The same backbone embeds both dates and the head sees "
          "[after, before, after − before] (1,728-d), adding 73,728 projection weights."),
    ('p', "**A3. Auxiliary pre-training.** Two epochs on the 6,492 FloodNet patches (training loss 0.179 → 0.104), "
          "then a reset optimiser and normal fine-tuning on the Germany roads."),
    ('p', "**A4. Road-focused network.** A whole crop contains houses, fields and rivers, and the label only concerns "
          "the road. I rasterise the known road line plus a 4 m buffer into a binary mask (it contains no flood "
          "information) and use it to pool features from two depths of the network. The head sees the global average "
          "plus the road-weighted averages of the final (576-d) and an intermediate (48-d) feature map. The global "
          "control is the same network with an all-ones mask, and a unit test asserts that the mask changes the logits "
          "for the focused model and not for the control."),
    ('code', "def pool(features, mask):          # mask: 1 on the road, 0 elsewhere (no flood labels)\n"
             "    w = F.interpolate(mask, size=features.shape[-2:], mode='area')\n"
             "    return (features * w).sum((2, 3)) / w.sum((2, 3)).clamp_min(1e-6)\n\n"
             "local = self.encoder[:9](image); final = self.encoder[9:](local)\n"
             "vector = torch.cat([final.mean((2, 3)), pool(final, mask), pool(local, mask)], 1)  # 576+576+48"),
    ('p', "**A5. Road bags with a ranking loss (multiple-instance learning).** A road label says flooding occurs "
          "*somewhere* along the road, not in every crop. So I treat a road as a bag of crop logits and pool the top "
          "two, and I add a pairwise ranking term that pushes flooded roads above the hardest dry roads from the same "
          "event:"),
    ('eq', 'L = BCE(bag) + 0.5·BCE(known crops) + 0.25·mean softplus(sₙ − sₚ + 1),  over the 4 hardest negatives n'),
    ('p', "**A6. Road-pixel segmentation.** For pixel-level flood maps I built a decoder that fuses three encoder "
          "scales (24, 48 and 576 channels) at stride 8, followed by 1×1 and 3×3 convolutions with GroupNorm and "
          "bilinear upsampling to full resolution. The loss is computed only on labelled road pixels (unknown = 255 is "
          "ignored):"),
    ('eq', 'L = BCE(road pixels) + 0.5·(1 − (2Σ p·y + 1) / (Σ p + Σ y + 1))'),
    ('h2', '4.2 Track B: frozen pretrained encoders'),
    ('p', "Each crop goes through a frozen encoder; I L2-normalise each embedding and average over the road. The "
          "classifier is standardisation → PCA to 64 dimensions (fit on training roads only) → L2-regularised logistic "
          "regression, with the regularisation strength chosen on validation AP. I also tried logistic regression "
          "without PCA, a class-balanced version, an RBF-kernel SVM and a small MLP."),
    ('table', 'Table 3. Encoders compared in Track B. All are used frozen.',
     ['Encoder', 'Type', 'Pretraining', 'Vector'],
     [['MobileNetV3-Small', 'CNN', 'ImageNet classification (1.3M labelled photos)', '576'],
      ['CLIP ViT-B/32', 'ViT', '400M web image–caption pairs', '512'],
      ['CLIP ViT-L/14', 'ViT (larger)', '400M web image–caption pairs', '768'],
      ['SigLIP ViT-B/16', 'ViT', 'WebLI image–text pairs, sigmoid loss', '768'],
      ['RemoteCLIP ViT-B/32', 'ViT', 'CLIP further trained on remote-sensing captions', '512'],
      ['RemoteCLIP ViT-L/14', 'ViT (larger)', 'CLIP further trained on remote-sensing captions', '768'],
      ['DINOv2 ViT-B/14', 'ViT', 'Self-supervised on 142M curated images, no text', '768']]),
    ('p', "**Zero-shot scoring with CLIP.** CLIP's image and text encoders share an embedding space, so I can score a "
          "road with no flood labels. I average the normalised text embeddings of prompts describing flooded and dry "
          "roads into two directions and score each road by the difference in cosine similarity. Because the crop "
          "embeddings eᵢ and directions are normalised, the mean over crops reduces to a single dot product:"),
    ('eq', 'score(road) = (1/n) Σᵢ [cos(eᵢ, t_flooded) − cos(eᵢ, t_dry)] = ē · (t_flooded − t_dry)'),
    ('p', "I fixed two prompt sets before scoring: 3 prompts per class (base) and 8 per class (extended), for example "
          "\"an aerial photo of a flooded road\" and \"an inundated road surrounded by brown floodwater\" versus "
          "\"an aerial photo of a dry road\" and \"an asphalt road with no flooding\". As a selection-free check I also "
          "rank-average all eight encoder-plus-classifier configurations (an ensemble)."),

    ('h1', '5. Experimental setup'),
    ('h2', '5.1 Training configuration'),
    ('table', 'Table 4. Training configuration of the Track A networks. All use AdamW with weight decay 1e-3, frozen '
              'BatchNorm and three seeds (2026, 2027, 2028), and select the checkpoint on validation only.',
     ['Model', 'Trainable / total params', 'LR (encoder / head)', 'Loss', 'Epochs (patience)', 'Batch'],
     [['A1 fine-tuned post-event', '681,633 / 964,001', '1e-5 / 1e-3', 'BCE', '15 (4)', '32'],
      ['A1 frozen control', '36,993 / 964,001', '— / 1e-3', 'BCE', '15 (4)', '32'],
      ['A2 paired before/after', '755,361 / 1,037,729', '1e-5 / 1e-3', 'BCE', '15 (4)', '32'],
      ['A3 FloodNet + Germany', '681,633 / 964,001', '1e-5 / 1e-3', 'BCE', '2 aux + 15 (4)', '32'],
      ['A4 road-focused, multi-event', '721,569 / 1,003,937', '1e-5 / 1e-3', 'BCE, clip 1', '20 (5)', '32'],
      ['A5 road bags, top-2', 'same backbone', '3e-6 / 3e-4', 'bag + local + rank', '12 (4)', '128 steps/ep'],
      ['A6 segmentation (tuned)', '748,801 / 1,031,169', '1e-5 / 3e-4', 'BCE + 0.5 Dice', '20 (4)', '16']]),
    ('p', "Checkpoints are chosen on validation only: hits@20 with AP as tie-breaker on the German validation region "
          "(A1–A3); mean per-event AP on held-out development hurricanes (Ian, or Ian + Laura) for A4; distinct-road "
          "precision@20 on Ian + Laura for A5; and macro-event F0.5 with a recall constraint, plus a validation-only "
          "threshold, for A6. Multi-event training uses a weighted sampler so each event and class is seen evenly."),
    ('h2', '5.2 Rules for an honest test'),
    ('bullets', [
        "**Each test set is scored once.** Every choice is made on validation; test events never enter fitting or "
        "selection. All seeds are reported, with no winner picked on test.",
        "**Protocols are written first.** For Track B, all 67 Germany variants and the selection rule were saved to a "
        "protocol file before any test score existed. My headline is the validation-selected model, not the best "
        "test number.",
        "**Reproduction and integrity checks.** New code had to reproduce old results exactly first (original CNN 15/20, "
        "AP 0.674; Idalia 3/20, AP 0.138; Valencia 2/20, AP 0.040). Downloaded GPU checkpoints were reloaded on CPU "
        "and reproduced the same top-20 sets (score correlation > 0.99999). The frozen controls were verified to leave "
        "every encoder tensor unchanged, while fine-tuned runs changed 29 encoder state tensors. Earlier result files "
        "are hash-checked (4,008 files) so no evaluation was silently overwritten.",
        "**Significance.** 2,000 bootstrap resamples of the test roads (seed 2026) give 95% confidence intervals for "
        "AP differences against the CNN."]),
    ('h2', '5.3 Compute and implementation'),
    ('p', "Code is Python 3.13 with PyTorch (2.13 + CUDA 12.6 on the cluster), torchvision, open_clip, timm and "
          "scikit-learn. All network training and embedding extraction ran as Slurm batch jobs on Rutgers iLab NVIDIA "
          "RTX A4500 GPUs (about 19 GB usable memory), launched from my laptop by a script that uploads the code, "
          "submits the job, streams the log and downloads checkpoints (job IDs in Appendix A). The models are small, "
          "so a single fine-tuning run takes about a minute; the cost was in the number of controlled runs, not in "
          "any one of them."),
    ('p', "Getting the jobs to run took several attempts, and a few problems taught me something. The shared Python "
          "environment kept trying to reinstall PyTorch and hit the disk quota, so I added a dry-run guard. A "
          "transformers 5 release broke the SigLIP tokenizer, so I pinned an older version. The most instructive bug "
          "was silent: OpenAI's CLIP weights were trained with the QuickGELU activation, and my first run loaded them "
          "with standard GELU. It still ran and gave plausible numbers (15/20, AP 0.645). With the correct activation the "
          "same weights gave 18/20 and AP 0.790, which would have changed my conclusion about CLIP."),

    ('h1', '6. Results'),
    ('h2', '6.1 Track A on Germany: does training the CNN help?'),
    ('fig', 'fig6_training.png', 'Figure 3. Learning curves on the Germany validation region (seed 2026). Training loss keeps '
            'falling while validation AP plateaus after epoch 4–5; the fine-tuned and frozen-encoder runs are almost '
            'identical, and FloodNet pre-training reaches a higher validation AP.', 6.5),
    ('table', 'Table 5. Track A on the Germany validation region (207 roads, 43 flooded): hits@20 per seed and mean AP.',
     ['Model', 'Hits / 20 (seeds 2026, 27, 28)', 'Mean', 'Mean AP'],
     [['Original frozen CNN + logistic regression', '12', '12', '0.546'],
      ['A1 fine-tuned encoder', '14, 15, 15', '14.67', '0.578'],
      ['A1 frozen-encoder control (same head)', '14, 15, 15', '14.67', '0.574'],
      ['A2 paired before/after, fine-tuned', '11', '11', '0.420'],
      ['A3 FloodNet pre-training + fine-tuning', '17, 16, 16', '16.33', '0.635']]),
    ('p', "Training the network beat the logistic baseline on validation (12 → 14.67), but the matched control shows "
          "that the gain came from the neural head and training procedure, not from updating the encoder: the "
          "fine-tuned and frozen runs tied seed for seed. The paired model overfitted (training loss fell from 0.428 to "
          "0.319 after its best epoch while validation hits dropped from 11 to 9). FloodNet pre-training was the best "
          "validation result I had, 81.7% precision. On the German test region, the original frozen post-event model "
          "found 15/20 (AP 0.674), the original paired model 10/20 (AP 0.476) and a pixel-change rule only 4/20. On "
          "Louisiana East (2,704 roads, 558 flooded), a revised road-local paired model found 12/20 versus 11/20 for the "
          "original."),
    ('h2', '6.2 Track B on Germany: frozen Vision Transformers'),
    ('fig', 'fig3_germany.png', 'Figure 4. Flooded roads in the first 20 checks on the held-out test region (233 roads, '
            '84 flooded). The ViT row is the model chosen on validation.', 6.3),
    ('table', 'Table 6. Every encoder on the German test region with the same PCA-64 + logistic classifier. Zero-shot uses '
              'the extended prompts. "Before + after" feeds [before, after, after − before] features to the same classifier.',
     ['Encoder', 'Hits / 20', 'AP', 'Zero-shot hits', 'Before + after: hits (AP)'],
     [['MobileNetV3-Small (CNN)', '15', '0.674', '—', '10 (0.476)'],
      ['CLIP ViT-B/32 (QuickGELU)', '18', '0.790', '12', '12 (0.564)'],
      ['CLIP ViT-L/14', '19', '0.801', '16', '14 (0.603)'],
      ['SigLIP ViT-B/16', '16', '0.711', '11', '15 (0.635)'],
      ['RemoteCLIP ViT-B/32', '18', '0.718', '6', '14 (0.598)'],
      ['RemoteCLIP ViT-L/14', '16', '0.727', '7', '17 (0.701)'],
      ['DINOv2 ViT-B/14', '19', '0.743', '—', '14 (0.618)']]),
    ('p', "All six ViTs found 16–19 flooded roads versus 15 for the CNN, and every ViT had a higher AP. The validation-"
          "selected model (RemoteCLIP B/32, logistic regression without PCA) found 17 with AP 0.759. Its AP gain "
          "over the CNN is +0.085 [−0.005, +0.175], which just touches zero. The selection-free ensemble reaches AP 0.786, "
          "+0.112 [+0.040, +0.175], and that interval excludes zero. So my claim is that ViT features rank flooded roads "
          "better than CNN features, not that one particular ViT is best. CLIP zero-shot, with no labels, found 11 (AP "
          "0.41). That is the zero-shot variant with the best validation AP, which was the standard-GELU B/32 load; "
          "the QuickGELU load in Table 6 found 12 (AP 0.39)."),
    ('p', "**Ablations.** Averaged over the eight encoder configurations, test AP was 0.759 for an RBF-SVM, 0.751 for "
          "logistic regression without PCA, 0.726 with PCA-64, 0.717 class-balanced and 0.699 for an MLP: extra capacity "
          "overfits 385 roads. Adding the before-flood image lowered AP for **all eight** encoders (by 0.03 to 0.23), "
          "the result that surprised me most; the two dates differ more in lighting, season, angle and resolution than "
          "water changes a road. CLIP L/14 (about 4× larger than B/32) helped little with labels (0.801 vs 0.790) but a "
          "lot zero-shot (16 vs 12). The extended prompts helped CLIP L/14 (13 → 16) and B/32 (10 → 12) but hurt "
          "RemoteCLIP (9 → 6), whose remote-sensing captions rarely mention floods."),
    ('fig', 'fig4_labels.png', 'Figure 5. Test AP when the classifier is trained on random subsets of the training roads '
            '(20 subsets per size). The dotted line is the CNN trained on all 385 roads.', 5.0),
    ('p', "**Label efficiency.** With only 64 labelled roads the ViTs already match or beat the CNN trained on all 385 "
          "(AP 0.65–0.69 versus 0.65), roughly six times fewer labels. For a disaster, where labelling has to happen "
          "fast, this is probably the most practical result in the project."),
    ('h2', '6.3 Transfer to unseen disasters'),
    ('fig', 'fig5_transfer.png', 'Figure 6. The same Germany-trained Track B models on two unseen disasters. The dashed line '
            'is random checking.', 6.3),
    ('table', 'Table 7. Unseen events: flooded roads in the first 20 checks (per seed where three were trained). '
              'Nothing was tuned on these events.',
     ['Model', 'Idalia (37 / 321)', 'Michael (6 / 282)', 'Valencia (61 / 3,966)'],
     [['Random checking', '2.3', '0.43', '0.31'],
      ['Original frozen CNN + logistic', '3', '1', '2'],
      ['A1 fine-tuned (Germany only)', '1, 0, 1', '1, 0, 1', '2, 3, 1'],
      ['A3 FloodNet + Germany', '0, 3, 2', '0, 0, 0', '10, 10, 9'],
      ['A4 road-focused, Germany+Harvey+Laura', '—', '3, 3, 2', '0, 11, 0'],
      ['A4 global control, same data', '—', '1, 0, 1', '0, 0, 0'],
      ['A4 road-focused, Germany+Harvey+Matthew', '—', '—', '18, 18, 19'],
      ['A4 global control, same data', '—', '—', '17, 18, 16'],
      ['B: ViT + classifier (RemoteCLIP B/32)', '11', '—', '1'],
      ['B: ensemble of 8 encoders', '0', '—', '6'],
      ['B: CLIP zero-shot (no labels)', '15', '—', '0'],
      ['B: all 12 zero-shot variants', '12–20', '—', '0–1']]),
    ('p', "**Idalia.** Every Germany-trained CNN collapsed (0–3 hits), including the FloodNet model that had 81.7% on "
          "validation. The frozen ViT classifier found 11, and CLIP zero-shot found 15, five times the CNN. All 12 "
          "zero-shot variants (6 models × 2 prompt sets) found 12–20, so 15 is not a lucky pick."),
    ('p', "**Michael.** Only 6 roads are flooded, so 6 is the maximum. The road-focused network beat its matched "
          "global control on every seed (3, 3, 2 versus 1, 0, 1), raising mean recall@20 from 11% to 44% and mean AP from "
          "0.054 to 0.159. This is the cleanest evidence in the project that a design choice, pooling under the road "
          "geometry, helps transfer."),
    ('p', "**Valencia.** Here the labels are a flood-extent map. Germany-only models found 0–7, and even the 6–7 hits "
          "of the best frozen-ViT classifiers and the ensemble cover only two or three distinct roads. Zero-shot found "
          "0–1, because a road inside the mapped area often shows no visible water. The road-focused network "
          "trained on three events, one of which (Matthew) also uses reviewed extent labels, found 18, 18 and 19 "
          "(91.7% precision, mean AP 0.506). Adjacent 100 m segments are correlated, so I also scored one segment per "
          "source road: 68.3% for the road-focused model versus 55.0% for its global control and 26.7% for FloodNet."),
    ('p', "**Brazil and Francine (failures).** On Brazil, where the flood map was made 8.5 hours after the photo, every "
          "model found 0–2 of 20 against a random 2.16; the validation-selected multiple-instance model (top-2 BCE) found "
          "1, 1, 2. On Francine, segmentation reached only 24.5% precision, 10.7% recall and 7.8% IoU (frozen) and 30.8% / "
          "9.3% / 7.5% (fine-tuned), averaged over three seeds; 84.8% of flooded-road pixels were missed by all three "
          "fine-tuned seeds. Fine-tuning traded recall for precision without improving IoU."),

    ('h1', '7. Discussion and key findings'),
    ('h2', '7.1 The failure that changed my plan'),
    ('p', "FloodNet pre-training gave my best validation numbers (16.3 of 20 on average, 81.7% precision, versus 14.7 "
          "without it), and I was pretty happy with that. Then I tested those exact checkpoints on Idalia and they found "
          "0, 3 and 2 flooded roads, no better than the original simple model. That was the moment I stopped trusting "
          "validation numbers on their own, added a matched control to every training comparison, and made a "
          "new-disaster test part of every claim. It is also what pushed me towards Track B."),
    ('h2', '7.2 What I learned'),
    ('numbered', [
        "**A better pretrained encoder helped more than fine-tuning.** With matched controls, updating the CNN's "
        "weights added zero hits on every seed, and neither version transferred to Idalia (0–1 hits). Switching to a frozen ViT added two flooded roads "
        "in Germany and eight on Idalia. With scarce labels, what the encoder was pretrained on matters more than "
        "whether its weights are updated, or how large it is.",
        "**A classifier learns its training disaster.** Every Germany-trained model lost to zero-shot on Idalia. It "
        "learned German satellite resolution, colours and labelling style; Idalia is Florida drone footage. CLIP's idea "
        "of \"a flooded road\" comes from hundreds of millions of image–caption pairs and is not tied to one place.",
        "**Labels must match what the image shows, or the model must be trained on that label type.** Zero-shot won on "
        "Idalia (labels = visible water) and scored 0 on Valencia (labels = extent map). The same Valencia test went from "
        "at most 7 (two or three distinct roads) to 18–19 when the trained network had seen extent-style labels from "
        "another event. When the map and the "
        "photo disagree in time, as in Brazil, nothing works.",
        "**Road geometry is a useful inductive bias.** Pooling under the road mask beat the identical global control on "
        "Michael (every seed) and on Valencia's distinct roads (68.3% vs 55.0%).",
        "**Validation is noisy at this scale.** With about 200 roads per region, validation AP was only weakly related to "
        "test AP (CLIP B/32: 0.49 on validation, 0.79 on test). That is why I fixed selection rules in advance and report "
        "every seed and variant.",
        "**Pixel-level flood mapping is much harder than ranking.** With IoU around 7.5%, dense segmentation from RGB "
        "alone is far from usable, while road-level ranking already gives useful shortlists."]),

    ('h1', '8. Limitations'),
    ('bullets', [
        "**Small counts.** A difference of one or two roads out of 20 is within noise (bootstrap hits interval for the "
        "selected ViT: −3 to +5). AP and confidence intervals are the more reliable evidence.",
        "**Seeds are not new geographies.** Three seeds on the same event measure training variance, not transfer.",
        "**Different label definitions.** Each dataset defines \"flooded\" differently, and none measures whether a "
        "road is passable. Florence (65 of 66 roads flooded) was uninformative: all 22 models scored 20/20.",
        "**Not yet tried.** I did not fine-tune the ViTs, and the trained CNN track used only MobileNetV3."]),

    ('h1', '9. Future work: the next technical steps'),
    ('bullets', [
        "**Parameter-efficient fine-tuning of the ViTs (LoRA)**, combined with the road-geometry pooling from A4, "
        "which so far has only been tested on the CNN.",
        "**Stronger segmentation decoders.** I have already implemented U-shaped skip decoders on MobileNetV3 (2.1M "
        "parameters), ResNet-34 (22.7M) and EfficientNet-B0 (5.8M) and verified them on synthetic data (training, resume and reload paths), but I did not "
        "train them: the available weak-label validation set had only five single-class images, so it could not "
        "select a model fairly.",
        "**Few-shot adaptation.** Label about 20 roads from each new disaster; the label-efficiency curve suggests a few "
        "dozen labels go a long way.",
        "**Diffusion-based augmentation.** Flooded roads are rare (95 in training); generating flooded versions of dry "
        "roads could add variety, kept only if validation improves.",
        "**Combining zero-shot and trained scores**, using a handful of new-event labels to decide how much to trust each."]),

    ('h1', '10. Conclusion'),
    ('p', "I set out to rank roads so that an analyst's first 20 checks after a flood find as many flooded roads as "
          "possible. I trained 37 network checkpoints on the GPU and compared seven pretrained encoders. On a held-out "
          "German region, frozen Vision Transformers with a linear classifier beat the CNN (17 versus 15 for the "
          "validation-selected model, 16–19 across all six) with about six times fewer labels, while fine-tuning the CNN "
          "added nothing over a matched frozen control. The more interesting results came from unseen disasters. On "
          "Idalia, CLIP using only the text \"a flooded road\" found 15 flooded roads where the Germany-trained CNN found "
          "3. On Valencia, nothing trained on Germany alone worked, but a road-focused network trained on three events "
          "with matching labels found 18–19. The best model in one place is not automatically the best in the next, "
          "and a model is only as useful as the match between its labels and its images."),
    ('p', "**Demo.** A small web page replays the saved model scores for Idalia step by step (crop, encode, score, rank) "
          "and shows the top 20 roads for each method: https://after-the-flood-ochre.vercel.app"),
    ('p', "**Code and results:** https://github.com/AravindKSaravu/after-the-flood"),
    ('p', "**AI use statement.** I used Claude Code throughout this project, working alongside my own thinking. I was "
          "actively involved at every stage: prompting and meta-prompting, coming up with ideas, and deciding what to try "
          "next. Claude Code helped me develop those ideas, write and debug the code, and draft this report. I learned "
          "every part of the work thoroughly, and I can explain all of the results."),
]

APPENDIX = [
    ('h1', 'Appendix A. Reproducibility'),
    ('p', "**Environment.** Python 3.13; local CPU PyTorch 2.10 / torchvision 0.25; cluster PyTorch 2.13.0+cu126 / "
          "torchvision 0.28 on NVIDIA RTX A4500; open_clip 2.32 (needs transformers < 5); timm; scikit-learn. Pinned "
          "versions are in requirements.txt."),
    ('table', 'Table A1. Rutgers iLab Slurm jobs behind the results.',
     ['Job ID', 'What it ran'],
     [['1356620', 'A1 fine-tuned post-event and A2 paired networks (seed 2026)'],
      ['1356789', 'A1 seeds 2027/2028 and three frozen-encoder controls'],
      ['1356821, 1357051', 'A3 FloodNet pre-training + fine-tuning (seeds 2026; 2027, 2028)'],
      ['1357150', 'A4 multi-event road-focused and global models (Germany + Harvey + Laura)'],
      ['1358081, 1358082', 'A4 expanded data build and training (Germany + Harvey + Matthew)'],
      ['1362431–1362433', 'A5 road bags: mean-BCE, top-2 BCE, top-2 ranking loss'],
      ['1364922, 1364923, 1365975', 'A6 road-pixel segmentation, tuned and frozen'],
      ['1367532, 1367603, 1368460', 'Track B embeddings: first VLM probe, 7-encoder comparison, transfer events']]),
    ('table', 'Table A2. Main entry points.',
     ['Script', 'Purpose'],
     [['dataset.py, benchmark.py', 'Split, crops, MobileNetV3 features, PCA + logistic baseline'],
      ['finetune.py --method post|paired [--freeze-encoder] [--aux-work data/FloodNet]', 'A1–A3 training'],
      ['multievent_train.py, rutgers_expansion.py', 'A4 road-focused / global training'],
      ['distinct_train.py', 'A5 road-bag training'],
      ['matched_model.py, matched_train.py', 'A6 segmentation'],
      ['foundation_embed.py → foundation_analysis.py', 'Track B embeddings (GPU) and local fitting/scoring'],
      ['transfer_embed.py → transfer_analysis.py', 'Track B transfer to Idalia and Valencia'],
      ['rutgers_*.py', 'Upload, submit, monitor and download each Slurm job (password typed in a hidden prompt)']]),
    ('p', "**Selection and seeds.** Seeds 2026, 2027, 2028 for all trained networks; bootstrap seed 2026; label-curve "
          "subsets use 20 random draws per size. Track B's protocol (results/foundation_ext/protocol.json) and the "
          "transfer protocol (results/transfer_ext/protocol.json) were written before scoring. Result files: "
          "results/metrics.json, results/data_experiments/, results/gpu_analysis/, results/multievent/, "
          "results/event_expansion/, results/valencia/, results/distinct_roads/, results/matched_roads/, "
          "results/foundation_ext/, results/transfer_ext/."),
]

REFERENCES = [
    "Hänsch, R., et al. (2022). SpaceNet 8: The detection of flooded roads and buildings. CVPR Workshops.",
    "Howard, A., et al. (2019). Searching for MobileNetV3. ICCV.",
    "Dosovitskiy, A., et al. (2021). An image is worth 16×16 words: Transformers for image recognition at scale. ICLR.",
    "Radford, A., et al. (2021). Learning transferable visual models from natural language supervision. ICML.",
    "Zhai, X., Mustafa, B., Kolesnikov, A., & Beyer, L. (2023). Sigmoid loss for language image pre-training. ICCV.",
    "Liu, F., et al. (2024). RemoteCLIP: A vision language foundation model for remote sensing. IEEE TGRS.",
    "Oquab, M., et al. (2024). DINOv2: Learning robust visual features without supervision. TMLR.",
    "Cherti, M., et al. (2023). Reproducible scaling laws for contrastive language-image learning. CVPR. (OpenCLIP)",
    "Rahnemoonfar, M., et al. (2021). FloodNet: A high resolution aerial imagery dataset for post flood scene understanding. IEEE Access.",
    "CRASAR, Texas A&M University (2024). CRASAR-U-DROIDs: drone imagery and road damage annotations, including "
    "Hurricane Idalia 2023. Hugging Face dataset CRASAR/CRASAR-U-DROIDs (CC BY 4.0).",
    "Inundation2Depth. Post-event imagery and reviewed inundation extent for Hurricanes Matthew and Florence. "
    "Zenodo, doi:10.5281/zenodo.17308287.",
    "Copernicus Emergency Management Service (2024). Rapid mapping activation EMSR773 (Spain floods, October 2024).",
    "Ilse, M., Tomczak, J., & Welling, M. (2018). Attention-based deep multiple instance learning. ICML.",
    "Milletari, F., Navab, N., & Ahmadi, S. (2016). V-Net: Fully convolutional neural networks for volumetric medical "
    "image segmentation (Dice loss). 3DV.",
    "Hu, E., et al. (2022). LoRA: Low-rank adaptation of large language models. ICLR.",
    "Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. JMLR.",
    "Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. NeurIPS.",
]
