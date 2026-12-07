# Content of the final report. Inline **bold** and *italic* are supported.
# Block types: ('h1', text) ('h2', text) ('p', text) ('bullets', [..]) ('numbered', [..])
#              ('fig', file, caption, width_in) ('table', caption, header, rows) ('eq', text)

TITLE = 'After the Flood: Ranking Roads for Flood Inspection with Pretrained Vision Models'
AUTHOR = 'Aravind Saravu'
META = 'Deep Learning, Fall 2026 · Rutgers University · December 7, 2026'

ABSTRACT = (
    "After a flood, aerial images arrive quickly, but the people reviewing them can only check a handful of "
    "roads. I framed this as a ranking problem: given every known road in an area, order them so that an "
    "analyst's first 20 checks find as many flooded roads as possible. Using the SpaceNet 8 Germany flood data "
    "with a train/validation/test split by region, I compared a frozen ImageNet CNN (MobileNetV3-Small) with six "
    "frozen Vision Transformers (CLIP, SigLIP, RemoteCLIP and DINOv2), each followed by a small logistic-regression "
    "classifier. I also tested CLIP zero-shot scoring, which uses no flood labels at all. On the held-out region "
    "(233 roads, 84 flooded), the CNN found 15 flooded roads in its first 20 checks. The ViT chosen on validation "
    "found 17, and the six ViTs ranged from 16 to 19. The ViTs also reached the CNN's full-data quality with about "
    "64 labelled roads instead of 385. I then ran the Germany-trained models, unchanged, on two disasters they had "
    "never seen. On Hurricane Idalia the CNN found 3 of 20 while CLIP zero-shot found 15. On Valencia, where the "
    "labels come from a flood-extent map rather than visible water, every method failed. My main takeaway is that "
    "the choice of pretrained encoder, and whether the labels describe what the image actually shows, mattered more "
    "than fine-tuning or classifier size."
)

BLOCKS = [
    ('h1', '1. Introduction and motivation'),
    ('p', "When a flood hits, emergency mapping teams usually have aerial or satellite images within a day. The images "
          "are not the bottleneck. Attention is. An analyst can only look closely at a small number of roads, or send "
          "someone to check them, and in the first hours nobody knows which roads matter. I wanted to find out whether "
          "deep learning could help decide where to look first."),
    ('p', "I chose to treat this as a **ranking** problem rather than plain classification. A flooded/dry classifier needs "
          "a threshold, and with imbalanced data a threshold that looks fine on paper can still put the wrong roads at "
          "the top of the list. A ranking matches how the tool would actually be used: sort every road by a flood score "
          "and check from the top until the budget runs out. I fixed that budget at 20 checks, so the main question "
          "became easy to state: *of the 20 roads a method tells you to check, how many are really flooded?*"),
    ('p', "I want to be clear about scope from the start. This is an inspection aid. It suggests where a person should "
          "look. It does not decide whether a road is safe to drive, it does not plan routes, and it does not replace a "
          "human check."),
    ('p', "The project went through a few stages. My first model, a small CNN with a linear classifier, did reasonably "
          "well on the German test region. An early attempt to improve it with extra training data looked great on "
          "validation and then fell apart on a new disaster (Section 7.1). That failure shaped the rest of the work. "
          "From then on I focused on two questions:"),
    ('numbered', ["Do modern pretrained Vision Transformers give better features than an ImageNet CNN when labels are scarce?",
                  "Does any of it still work on a disaster the model has never seen?"]),
    ('p', "My contributions are:"),
    ('bullets', [
        "A road-level ranking benchmark on SpaceNet 8 with a region-based split and a fixed 20-check budget.",
        "A controlled comparison of one CNN and six ViT encoders using the same crops, classifier and evaluation, "
        "plus zero-shot ranking from CLIP text prompts.",
        "Ablations on fine-tuning versus freezing, classifier size, adding the before-flood image, model size, prompt "
        "sets and the number of labels.",
        "A transfer test on two unseen disasters (Hurricane Idalia 2023 and Valencia 2024) with no retraining, and an "
        "analysis of why the method works on one and fails on the other."]),

    ('h1', '2. Problem setup'),
    ('p', "Each area has a set of known roads. A model gives every road a score, the roads are sorted by score, and the "
          "analyst checks the first 20. I used two metrics:"),
    ('bullets', [
        "**Flooded roads in the first 20** (equivalently precision@20 = hits / 20). This is the main number, because it "
        "is exactly what the analyst experiences.",
        "**Average precision (AP)** over the whole ranked list. A count out of 20 jumps around a lot, so I used AP to "
        "choose models on the validation set and to run significance tests."]),
    ('p', "I also report a **random baseline** next to every result: the number of flooded roads you would expect from "
          "picking 20 roads blindly, which is 20 × (flooded roads / all roads). This matters because the share of flooded "
          "roads is very different between datasets: 36% in the German test region, 11.5% in Idalia and 1.5% in "
          "Valencia. Finding 3 of 20 means something very different in each case."),

    ('h1', '3. Data'),
    ('h2', '3.1 SpaceNet 8 (training and main test)'),
    ('p', "SpaceNet 8 covers the July 2021 floods in western Germany. It provides high-resolution pre- and post-event "
          "imagery and road geometry, with each road segment labelled flooded or not flooded. I worked at the road "
          "level, so every labelled road segment is one item to rank."),
    ('p', "**Splitting by region.** My first instinct was a random split, but neighbouring roads share image tiles, "
          "lighting and flood conditions. A random split would put near-duplicates on both sides and make the test "
          "score look better than it really is. Instead I split the area by longitude into three bands: west for "
          "training, centre for validation and east for testing. I dropped boundary tiles and any road whose source "
          "identity crossed two bands. The test region is a place the model never saw during training or model "
          "selection."),
    ('table', 'Table 1. Germany split. Each road has about 7 crops of 128 × 128 pixels.',
     ['Split', 'Region', 'Roads', 'Flooded', 'Crops'],
     [['Train', 'West', '385', '95', '2,710'],
      ['Validation', 'Centre', '207', '43', '1,523'],
      ['Test', 'East', '233', '84', '1,850']]),
    ('p', "For every road I cut 128 × 128-pixel crops of the post-event image along the road line, about 7 per road. "
          "The training set is small: 385 roads, of which only 95 are flooded. That one fact drove most of my design "
          "choices."),
    ('h2', '3.2 Transfer test sets (testing only)'),
    ('bullets', [
        "**Hurricane Idalia, 2023 (Steinhatchee, Florida).** A drone orthomosaic from the CRASAR-U-DROIDs dataset, with "
        "human-drawn flooding polygons. A road counts as flooded if it crosses a flooding polygon. After excluding roads "
        "with unknown labels, there are 321 roads, 37 of them flooded, and 1,005 crops. Random checking finds 2.3.",
        "**Valencia, 2024 (Algemesí, Spain).** A GeoEye-1 satellite image from 31 October 2024. The labels come from the "
        "Copernicus Emergency Management Service flood-extent map (EMSR773), intersected with 100 m road segments. "
        "There are 3,966 segments, 61 flooded. Random checking finds 0.3. Note that a label here means \"inside the "
        "mapped flood area\", not \"water visible on the road\"."]),
    ('p', "Neither event was used to train, tune or select anything."),
    ('fig', 'fig2_examples.png', 'Figure 1. Example road crops from the Idalia drone imagery. A blue border means the '
            'road is labelled flooded and grey means dry. The model never sees these labels at test time.', 6.0),

    ('h1', '4. Approach'),
    ('fig', 'fig1_pipeline.png', 'Figure 2. The pipeline. Only the small classifier is trained. The zero-shot version '
            'replaces it with a comparison against text prompts and uses no labels.', 6.5),
    ('h2', '4.1 Frozen pretrained encoder'),
    ('p', "Each crop goes through a pretrained image encoder, which turns it into a feature vector (an embedding). I "
          "L2-normalise each crop embedding and average them over the road, giving one vector per road. Averaging helps "
          "because a single crop can be hidden by trees or land on a dry stretch, while the label belongs to the whole "
          "road."),
    ('p', "I kept the encoders **frozen**: their weights are used exactly as pretrained and never updated. With 95 "
          "flooded training roads, updating millions of weights is an easy way to memorise the training set. I tested "
          "this directly instead of assuming it (Section 6.2)."),
    ('table', 'Table 2. Encoders compared. All are used frozen.',
     ['Encoder', 'Type', 'Pretraining', 'Vector size'],
     [['MobileNetV3-Small', 'CNN', 'ImageNet classification (1.3M labelled photos)', '576'],
      ['CLIP ViT-B/32', 'ViT', '400M web image–caption pairs', '512'],
      ['CLIP ViT-L/14', 'ViT (larger)', '400M web image–caption pairs', '768'],
      ['SigLIP ViT-B/16', 'ViT', 'WebLI image–text pairs, sigmoid loss', '768'],
      ['RemoteCLIP ViT-B/32', 'ViT', 'CLIP further trained on remote-sensing captions', '512'],
      ['RemoteCLIP ViT-L/14', 'ViT (larger)', 'CLIP further trained on remote-sensing captions', '768'],
      ['DINOv2 ViT-B/14', 'ViT', 'Self-supervised on 142M curated images, no text', '768']]),
    ('p', "MobileNetV3-Small was my baseline: a small, fast, standard transfer-learning model that runs on a laptop. I "
          "picked the ViTs to cover three kinds of pretraining: language-supervised on general web data (CLIP, SigLIP), "
          "language-supervised on remote-sensing data (RemoteCLIP), and self-supervised with no language at all "
          "(DINOv2). That way I could ask whether what an encoder was trained on matters more than its architecture."),
    ('h2', '4.2 Classifier'),
    ('p', "On top of each road vector I fit a deliberately simple classifier. The features are standardised and reduced "
          "to 64 dimensions with PCA (fit on training roads only), then passed to an L2-regularised logistic regression. "
          "The regularisation strength is chosen on validation AP. I also tried logistic regression without PCA, a "
          "class-balanced version, an RBF-kernel SVM and a small MLP. Roads are ranked by the predicted probability of "
          "being flooded."),
    ('h2', '4.3 Zero-shot ranking with CLIP'),
    ('p', "CLIP has an image encoder and a text encoder that were trained together, so matching images and captions end "
          "up close to each other. That means I can score a road without a single flood label. I embed a set of "
          "sentences describing flooded roads and a set describing dry roads, average each set into one direction, and "
          "score each road by how much closer it is to \"flooded\" than to \"dry\":"),
    ('eq', 'score(road) = mean over crops [ cos(crop, t_flooded) − cos(crop, t_dry) ]'),
    ('p', "I wrote two prompt sets before scoring anything: a base set with 3 prompts per class and an extended set with "
          "8. Examples are \"an aerial photo of a flooded road\" and \"an inundated road surrounded by brown floodwater\" "
          "versus \"an aerial photo of a dry road\" and \"an asphalt road with no flooding\"."),
    ('h2', '4.4 Ensemble'),
    ('p', "As a check that does not rely on picking a single winner, I also averaged the rank positions from all eight "
          "encoder-plus-classifier configurations. The two CLIP B/32 configurations, explained in Section 5.2, are counted "
          "separately."),

    ('h1', '5. Experimental setup'),
    ('h2', '5.1 Rules for an honest test'),
    ('p', "I compared 67 variants on Germany: encoders, classifiers, prompt sets, before/after inputs and ensembles. "
          "With that many options it is very easy to fool yourself, so I followed a few fixed rules:"),
    ('bullets', [
        "**The test region is scored once.** Every choice (regularisation, classifier, prompt set and the final model) "
        "was made on validation AP only.",
        "**The protocol is written first.** The full list of variants and the selection rule went into a protocol file "
        "before any test score was computed. My headline result is the model chosen on validation, not the best test "
        "number.",
        "**Reproduction checks.** Before trusting any new code, I checked that it reproduced old results exactly: the "
        "original CNN (15/20, AP 0.674) and an earlier CLIP zero-shot run (10/20). For the transfer study, the original "
        "CNN reproduced its frozen scores on Idalia (3/20, AP 0.138) and Valencia (2/20, AP 0.040).",
        "**Significance.** I resampled the test roads 2,000 times (bootstrap, seed 2026) to get 95% confidence "
        "intervals for each model's AP gain over the CNN.",
        "**No retraining on new events.** For Idalia and Valencia, the Germany-trained classifiers were applied "
        "unchanged, and the zero-shot prompt set was the one Germany validation preferred."]),
    ('h2', '5.2 Implementation and compute'),
    ('p', "Everything is written in Python with PyTorch. I used open_clip for the CLIP, SigLIP and RemoteCLIP models, "
          "timm for DINOv2 and torchvision for MobileNetV3, plus scikit-learn for PCA, logistic regression and the SVM. "
          "Embedding extraction and the fine-tuning experiments ran as Slurm batch jobs on a Rutgers iLab GPU (NVIDIA RTX "
          "A4500). The GPU jobs only computed embeddings. All classifier fitting and scoring happened afterwards on my "
          "laptop, where each classifier trains in a few seconds."),
    ('p', "Getting the iLab jobs to run took several attempts. The shared Python environment kept trying to reinstall "
          "PyTorch and ran out of disk quota. A transformers 5 release broke the SigLIP tokenizer, so I had to pin an "
          "older version. The most instructive problem was a configuration mistake: OpenAI's CLIP weights were trained "
          "with the QuickGELU activation, and my first run loaded them with standard GELU. The model still ran and gave "
          "reasonable-looking numbers (15/20, AP 0.645). With the correct activation, the same weights gave 18/20 and "
          "AP 0.790. A silent mismatch like that is easy to miss, and it would have changed my conclusion about CLIP."),

    ('h1', '6. Results'),
    ('h2', '6.1 Main result: the held-out German region'),
    ('fig', 'fig3_germany.png', 'Figure 3. Flooded roads in the first 20 checks on the held-out test region (233 roads, '
            '84 flooded). The ViT row is the model chosen on validation.', 6.3),
    ('p', "Random checking finds about 7 flooded roads, and a classic pixel-change rule (no learning) finds only 4. The "
          "CNN with a logistic classifier finds 15. The ViT chosen on validation, RemoteCLIP ViT-B/32 with logistic "
          "regression, finds 17. CLIP zero-shot, with no labels at all, finds 11, which is clearly better than random "
          "but well behind the trained models."),
    ('table', 'Table 3. Every encoder on the German test region, with the same PCA-64 + logistic classifier. Zero-shot uses the '
              'extended prompt set. "Before + after" feeds [before, after, after − before] features to the same classifier.',
     ['Encoder', 'Classifier: hits / 20', 'Classifier: AP', 'Zero-shot hits / 20', 'Before + after: hits / 20 (AP)'],
     [['MobileNetV3-Small (CNN)', '15', '0.674', '—', '10 (0.476)'],
      ['CLIP ViT-B/32', '18', '0.790', '12', '12 (0.564)'],
      ['CLIP ViT-L/14', '19', '0.801', '16', '14 (0.603)'],
      ['SigLIP ViT-B/16', '16', '0.711', '11', '15 (0.635)'],
      ['RemoteCLIP ViT-B/32', '18', '0.718', '6', '14 (0.598)'],
      ['RemoteCLIP ViT-L/14', '16', '0.727', '7', '17 (0.701)'],
      ['DINOv2 ViT-B/14', '19', '0.743', '—', '14 (0.618)']]),
    ('p', "Every one of the six ViTs found between 16 and 19 flooded roads, compared with 15 for the CNN, and every ViT "
          "had a higher AP. The best single test number (19, from CLIP L/14 and DINOv2) is not my headline. Choosing a "
          "winner by its test score would be using the test set for model selection. The validation-selected model "
          "(RemoteCLIP B/32, with logistic regression and no PCA) found 17, with AP 0.759."),
    ('p', "To be honest about uncertainty: for that single selected model, the bootstrap interval on the AP gain over the "
          "CNN is +0.085 [−0.005, +0.175], which just touches zero. The ensemble, which involves no selection, reaches AP "
          "0.786 with a gain of +0.112 [+0.040, +0.175], and that interval excludes zero. So the claim I am comfortable "
          "making is that ViT features rank flooded roads better than the CNN features, not that one particular ViT is "
          "the best."),
    ('h2', '6.2 What else I tested'),
    ('p', "**Fine-tuning versus frozen.** I fine-tuned the CNN's last blocks on the GPU and compared it with an identical "
          "setup that kept the encoder frozen, over three random seeds. Both averaged 14.67 of 20 on validation (AP 0.578 "
          "versus 0.574). Fine-tuning added nothing here, and on Idalia the fine-tuned seeds found 1, 0 and 1 flooded "
          "roads against 3 for the original frozen model. With this little data, swapping in a better frozen encoder "
          "(15 → 17) helped more than updating the weights."),
    ('table', 'Table 4. Classifier choice, test AP averaged over the 8 encoder configurations.',
     ['Classifier', 'Mean test AP'],
     [['RBF-kernel SVM', '0.759'], ['Logistic regression, no PCA', '0.751'], ['PCA-64 + logistic (default)', '0.726'],
      ['Class-balanced logistic', '0.717'], ['Small MLP', '0.699']]),
    ('p', "**Classifier size.** The MLP was the worst classifier on average (Table 4). With 385 training roads, extra "
          "capacity mostly overfits. Class balancing did not help either, which makes sense: a ranking does not depend "
          "on where the decision threshold sits."),
    ('p', "**Adding the before-flood image.** This was the result that surprised me most. I expected comparing before "
          "and after to be the obvious way to find water. Instead, adding the before image lowered AP for **all eight** "
          "encoders, by 0.03 to 0.23, and found fewer flooded roads for seven of them (Table 3). Looking at the crops, "
          "the two dates differ in lighting, season, sensor angle and resolution, and those changes are much bigger "
          "than the change caused by water on a road."),
    ('p', "**Bigger models.** CLIP ViT-L/14 is about four times larger than B/32. With labels it gained very little (19 "
          "versus 18, AP 0.801 versus 0.790). Without labels it helped a lot (zero-shot 16 versus 12). RemoteCLIP L/14 "
          "was actually worse than RemoteCLIP B/32 at 16 versus 18. Size helps most when there are no labels to lean on."),
    ('p', "**Prompts.** The extended prompt set helped CLIP L/14 (13 → 16) and CLIP B/32 (10 → 12), did nothing for "
          "SigLIP (11 → 11) and hurt RemoteCLIP (9 → 6 for B/32 and 8 → 7 for L/14). RemoteCLIP is good with labels but "
          "weak at zero-shot. My guess is that its remote-sensing captions describe land use and rarely mention "
          "floods, so its text side never learned the concept."),
    ('h2', '6.3 How many labels do you need?'),
    ('fig', 'fig4_labels.png', 'Figure 4. Test AP when the classifier is trained on random subsets of the training roads '
            '(20 subsets per size, fixed classifier). The dotted line is the CNN trained on all 385 roads.', 5.0),
    ('p', "To see how much the encoders' pretraining substitutes for labelled data, I retrained the classifier on random "
          "subsets of 16, 64, 128 and all 385 training roads. With only 64 labelled roads, the ViT encoders already "
          "match or beat the CNN trained on all 385 (AP about 0.65–0.69 versus 0.65). That is roughly six times fewer "
          "labels. For a disaster setting, where labelling has to happen fast, this is probably the most practical "
          "result in the project."),
    ('h2', '6.4 New disasters, no retraining'),
    ('fig', 'fig5_transfer.png', 'Figure 5. The same Germany-trained models on two unseen disasters. The dashed line is '
            'random checking.', 6.3),
    ('table', 'Table 5. Transfer results: flooded roads in the first 20 (AP). Nothing was tuned on these events.',
     ['Method', 'Idalia (321 roads, 37 flooded)', 'Valencia (3,966 locations, 61 flooded)'],
     [['Random checking', '2.3', '0.3'],
      ['CNN + classifier (original model)', '3 (0.138)', '2 (0.040)'],
      ['ViT + classifier (RemoteCLIP B/32, validation-selected)', '11 (0.362)', '1 (0.066)'],
      ['Ensemble of 8 encoders', '0 (0.072)', '6 (0.120)'],
      ['ViT, no labels (CLIP B/32 zero-shot)', '15 (0.736)', '0 (0.014)'],
      ['All 12 zero-shot variants (range)', '12–20', '0–1']]),
    ('p', "**Idalia.** The CNN, which found 15 of 20 in Germany, found only 3 here, barely above random. "
          "The ViT classifier found 11. CLIP zero-shot found 15, five times the CNN. To make sure 15 was not a lucky "
          "pick, I checked all 12 zero-shot variants (6 models × 2 prompt sets). Every one found between 12 and 20, "
          "and every one beat every Germany-trained classifier."),
    ('p', "**Valencia.** Everything failed. The best results were 6 hits for the ensemble and 7 for three of the single "
          "encoder classifiers (CLIP L/14, RemoteCLIP L/14 and DINOv2), but those hits are neighbouring 100 m segments of "
          "only two or three distinct roads, so I do not count them as a real success. Zero-shot found at most 1."),
    ('p', "The two events also disagree with each other. The ensemble was the worst method on Idalia and the best on "
          "Valencia, and the ViT classifier showed the opposite pattern. No trained model was better everywhere."),

    ('h1', '7. Discussion and key findings'),
    ('h2', '7.1 The failure that changed my plan'),
    ('p', "Before the ViT work, I tried to improve the CNN by adding more training data. I took 6,492 road patches from "
          "FloodNet, a drone dataset from Hurricane Harvey, used them as an extra training stage, and then fine-tuned on "
          "Germany. On German validation it found 16.3 of 20 on average over three seeds (81.7% precision), compared "
          "with 14.7 without it. I was pretty happy with that. Then I tested those same checkpoints on Idalia, and they "
          "found 0, 3 and 2 flooded roads, no better than the original simple model. That was the moment I stopped "
          "trusting validation numbers on their own and made a new-disaster test part of every claim in this report."),
    ('h2', '7.2 What I learned'),
    ('numbered', [
        "**A better pretrained encoder helped more than fine-tuning.** Fine-tuning the CNN gained nothing. Switching to "
        "a frozen ViT gained two flooded roads in Germany and eight on Idalia. When labels are scarce, the knowledge "
        "already inside the encoder does most of the work, and what it was pretrained on matters more than its size.",
        "**A classifier learns its training disaster.** The ViT classifier was among the best in Germany but lost to "
        "zero-shot on Idalia (11 versus 15). It learned what flooded roads look like in German satellite images: that "
        "resolution, those colours, that labelling style. Idalia is Florida drone footage. CLIP's idea of \"a flooded "
        "road\" comes from hundreds of millions of image–caption pairs and is not tied to one place.",
        "**Labels must match what the image shows.** Zero-shot did best on Idalia, where people labelled water they "
        "could see, and worst on Valencia, where labels come from a flood-extent map. A road can sit inside the "
        "mapped flood area and still look dry in the photo, because the water drained before the image was taken, "
        "trees hide it, or the resolution is too coarse. A vision model cannot find what the image does not show. "
        "In this project, the meaning of the labels mattered more than which network I used.",
        "**Validation is noisy at this scale.** With about 200 roads per region, validation AP was only weakly "
        "related to test AP. CLIP B/32 scored 0.49 on validation but 0.79 on test. This is why I fixed the selection "
        "rule in advance, reported every variant, and leaned on the selection-free ensemble for the significance claim."]),

    ('h1', '8. Limitations'),
    ('bullets', [
        "**Small counts.** Out of 20 checks, a difference of one or two roads is within noise. The bootstrap interval "
        "on hits for the selected model is −3 to +5. AP and the confidence intervals are the more reliable evidence.",
        "**One training dataset.** All training labels come from one flood in one country.",
        "**Two transfer events.** One is drone imagery and one is satellite imagery. They are case studies, not a "
        "general law about how these models transfer.",
        "**Different label definitions.** Each dataset defines \"flooded\" differently, and none of them measures "
        "whether a road is passable.",
        "**Untested options.** I did not fine-tune the ViTs and did not try a ResNet baseline. Both would be "
        "reasonable additions."]),

    ('h1', '9. Future work'),
    ('bullets', [
        "**Label about 20 roads from each new disaster and adapt.** The label-efficiency curve suggests that a few "
        "dozen labels go a long way, and this directly targets the \"classifier learns its training disaster\" problem.",
        "**Train on many disasters with consistent labels**, so the classifier cannot latch onto one event's look.",
        "**Generate extra flooded-road images with a diffusion model.** Flooded roads are rare (95 in training), and "
        "synthetic examples, for instance a dry road edited to look flooded, could add variety. I would keep them only "
        "if they improve validation scores.",
        "**Combine zero-shot and trained scores**, for example by using a handful of new-event labels to decide how "
        "much to trust each one.",
        "**Parameter-efficient fine-tuning of the ViTs** (for example LoRA) once more labelled data is available."]),

    ('h1', '10. Conclusion'),
    ('p', "I set out to rank roads so that an analyst's first 20 checks after a flood find as many flooded roads as "
          "possible. On a held-out German region, frozen Vision Transformers with a simple linear classifier beat an "
          "ImageNet CNN (17 versus 15 flooded roads for the validation-selected model, and 16 to 19 across all six "
          "ViTs), and they did it with about six times fewer labels. The more interesting result came from testing on "
          "disasters the models had never seen. On Hurricane Idalia, the same Germany-trained CNN found 3 flooded roads "
          "in 20 checks, while CLIP, using nothing but the text \"a flooded road\", found 15. On Valencia, where labels "
          "come from a map rather than visible water, nothing worked. The best model in one place is not automatically "
          "the best in the next, and a vision model is only as useful as the match between its labels and its images."),
    ('p', "**Demo.** I built a small web page that replays the saved model scores for Idalia step by step (crop, encode, "
          "score, rank) and shows the top 20 roads for each method: "
          "https://claude.ai/artifact/5CzfTd9MHRABcmedVuN4au"),
    ('p', "**Code and results:** https://github.com/AravindKSaravu/after-the-flood"),
    ('p', "**AI use statement.** I used Claude Code throughout this project, working alongside my own thinking. I was "
          "actively involved at every stage: prompting and meta-prompting, coming up with ideas, and deciding what to try "
          "next. Claude Code helped me develop those ideas, write and debug the code, and draft this report. I learned "
          "every part of the work thoroughly, and I can explain all of the results."),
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
    "Copernicus Emergency Management Service (2024). Rapid mapping activation EMSR773 (Spain floods, October 2024).",
    "Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. JMLR.",
    "Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. NeurIPS.",
]
