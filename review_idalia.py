"""Render alignment QA and saved external shortlist evidence without model fitting."""
import csv
import json
from pathlib import Path

from affine import Affine
from PIL import Image, ImageDraw, ImageFont
import rasterio
from rasterio.enums import Resampling

OUT = Path('results/independent_idalia')
WORK = Path('work/idalia')
FONT = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 16)


def evidence(rows, title, filename, captions=None):
    meta = json.loads((OUT / 'preprocessing.json').read_text())
    affine = Affine(*meta['grid_transform'][:6])
    canvas = Image.new('RGB', (1150, 65 + len(rows) * 300), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((15, 10), title, fill='black', font=FONT)
    draw.text((15, 33), 'Left: model input. Right: same crop with aligned road in cyan. Labels are published annotations.', fill='black', font=FONT)
    for i, row in enumerate(rows):
        crop = row['crops'][len(row['crops']) // 2]
        rgb = Image.open(WORK / 'crops' / crop['image']).convert('RGB')
        overlay = rgb.copy()
        coords = [(~affine) * tuple(pt) for pt in row['metric_coordinates']]
        left, top = crop['window']
        ImageDraw.Draw(overlay).line([(x - left, y - top) for x, y in coords], fill=(0, 255, 255), width=2)
        y = 65 + i * 300
        canvas.paste(rgb.resize((256, 256)), (10, y))
        canvas.paste(overlay.resize((256, 256)), (280, y))
        text = [row['segment_id'], f'Flood label: {row["label"]}',
                f'Length: {row["length_m"]:.1f}m; crops: {len(row["crops"])}',
                *row['annotation_labels']]
        if captions:
            text += captions[row['segment_id']]
        for j, line in enumerate(text):
            draw.text((550, y + j * 23), line, font=FONT, fill='black')
    canvas.save(OUT / filename)


def main():
    if (OUT / 'frozen_outputs.json').exists():
        from independent_idalia import sha
        for name, digest in json.loads((OUT / 'frozen_outputs.json').read_text()).items():
            assert sha(OUT / name) == digest, name
        print('Verified frozen review outputs; no files changed.')
        return
    rows = [r for r in json.loads((OUT / 'manifest.json').read_text()) if r['status'] == 'eligible']
    qa = [r for label in (0, 1) for r in [r for r in rows if r['label'] == label][:2]]
    evidence(qa, 'Florida: alignment check before model scoring', 'alignment_qa.jpg')
    path = OUT / 'FloodNet_2026_predictions.csv'
    if not path.exists():
        return
    ranks = {}
    for name in ['original_post_logistic', 'Germany_only_2026', 'FloodNet_2026', 'FloodNet_2027']:
        ranks[name] = {r['segment_id']: r for r in csv.DictReader((OUT / f'{name}_predictions.csv').open())}
    fn = ranks['FloodNet_2026']
    ordered = sorted(rows, key=lambda r: int(fn[r['segment_id']]['rank']))
    cases = []
    for subset in [[r for r in ordered[:20] if not r['label']],
                   [r for r in ordered[20:] if r['label']]]:
        cases.extend(subset[:2])
    seen = {r['segment_id'] for r in cases}
    cases.extend(sorted([r for r in rows if r['segment_id'] not in seen and r['label'] and
                         int(ranks['FloodNet_2027'][r['segment_id']]['rank']) <= 20],
                        key=lambda r: int(ranks['FloodNet_2027'][r['segment_id']]['rank']))[:2])
    captions = {r['segment_id']: [f'{name}: rank {rank[r["segment_id"]]["rank"]}'
                                for name, rank in ranks.items()] for r in cases}
    evidence(cases, 'Florida: false alarms and missed flooding (seed 2026), then hits from seed 2027', 'error_cases.jpg', captions)
    save_cases = [{**r, 'ranks': {n: int(v[r['segment_id']]['rank']) for n, v in ranks.items()}} for r in cases]
    (OUT / 'error_cases.json').write_text(json.dumps(save_cases, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
