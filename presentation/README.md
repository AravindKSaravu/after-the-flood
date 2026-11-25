# Final presentation deck (3 slides, 3 minutes)

- Live deck (private Claude artifact; download as PowerPoint or PDF from its Share/Export menu): https://claude.ai/artifact/WfNv7rSsKtibeBLGgLVadk
- Preview of all three slides: [deck-preview.png](deck-preview.png)
- Sources: `deck/project/deck.json`, `deck/project/deck.css`, `deck/project/slides/*.html` (publish with `root` = `presentation/deck`). Each slide's `<aside>` holds its speaker script (about 50 / 70 / 60 seconds) and likely Q&A answers.
- Slide-1 photos: `images/`, real 128-px Hurricane Idalia 2023 road crops (`work/idalia/crops`). The two flooded crops were CLIP zero-shot's #1 and #4 picks.

| Slide | Message | Numbers (all checked against result files) |
| --- | --- | --- |
| 1. Motivation and approach | "After a flood, which 20 roads should responders check first?" Pipeline: image → road crops → pretrained encoder → trained head or zero-shot → top-20 queue | SpaceNet 8 Germany, 825 roads, frozen geographic split |
| 2. Key result | Foundation models find more flooded roads on the held-out Germany test | Change detector 4, random 7.2, CLIP zero-shot 11, CNN 15, RemoteCLIP probe 17, 8-encoder ensemble 17; AP 0.67 → 0.79 (significant); 6× fewer labels; before-image hurt 8 of 8 encoders. Sources: `results/metrics.json`, `results/foundation_ext/metrics.json` |
| 3. Generalization and lessons | On new disasters, the labels decide what transfers | Idalia: CNN 3, probe 11, ensemble 0, zero-shot 15; Valencia: 2, 1, 6, 0. Source: `results/transfer_ext/metrics.json` |

Presenter name is on slide 1.

## Live demo

Live (private Claude artifact; linked from slide 3's footer): https://claude.ai/artifact/5CzfTd9MHRABcmedVuN4au. Offline backup: `demo/demo.html` (double-click). It opens on Hurricane Idalia. Pick a model and press **Analyze roads**: four pipeline steps (crops, encode, score, rank) replay the saved run with each sample road's real score (for zero-shot, its similarity to “a flooded road” vs “a dry road”), then each model's first 20 road picks appear for the Germany test and Hurricane Idalia, with true answers as borders and a toggle to hide them. Rebuild with `.venv/Scripts/python.exe presentation/build_demo.py` from frozen predictions; it checks the counts against the result files.

The deck follows the course rubric (technical depth, evaluation and reproducibility, novelty and demo, presentation).
