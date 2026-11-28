"""Export an immutable question snapshot to a Google Forms import folder."""
import argparse
import csv
import hashlib
import io
import json
import random
from pathlib import Path

from PIL import Image, ImageCms, ImageDraw, ImageFont, ImageOps

from evaluation.survey_builder import Builder, OUTPUT, ROOT

CATEGORIES = {
    'visual': 'Визуальное сходство',
    'text': 'Соответствие тексту',
    'color': 'Цветовое сходство',
    'emotion': 'Эмоциональное сходство',
    'multimodal': 'Изображение и текст',
    'cross_domain': 'Фото — живопись и графика',
}
TRANSLATIONS = {
    'Ночная улица с машинами': 'A street at night with cars',
    'Дом зимой': 'A house in winter',
    'Кот на диване': 'A cat on a sofa',
    'Лодка у моста': 'A boat near a bridge',
    'В синем цвете': 'In blue',
    'Заполненная людьми': 'Crowded with people',
    'Но как масляная картина': 'But as an oil painting',
    'Но с древней архитектурой': 'But with ancient architecture',
}


def font(size, bold=False):
    p = Path('C:/Windows/Fonts') / ('arialbd.ttf' if bold else 'arial.ttf')
    return ImageFont.truetype(str(p), size)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def json_file(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def load_image(builder, item):
    row = builder.image(item['image_id'])
    path = Path(row['root_path']) / row['relative_path']
    if sha(path) != item['sha256']:
        raise ValueError(f'Original image changed: {item["image_id"]}')
    with Image.open(path) as src:
        oriented = ImageOps.exif_transpose(src)
        rgba = oriented.convert('RGBA')
        alpha = rgba.getchannel('A')
        rgb = oriented.convert('RGB')
        if oriented.info.get('icc_profile'):
            try:
                prof = ImageCms.ImageCmsProfile(io.BytesIO(oriented.info['icc_profile']))
                converted = ImageCms.profileToProfile(
                    oriented if oriented.mode in ('RGB','CMYK','L') else rgb,
                    prof, ImageCms.createProfile('sRGB'), outputMode='RGB')
                rgb = converted
            except (OSError, ValueError, ImageCms.PyCMSError):
                pass
        out = Image.new('RGB', rgb.size, 'white')
        out.paste(rgb, mask=alpha)
        return out


def collage(builder, question, ordered, dest):


    width, panel_w, panel_h = 1200, 558, 390
    gap, pad, label_h = 24, 30, 50
    rows = (len(ordered) + 1) // 2
    ref_h = panel_h + label_h + gap if question['reference'] else 0
    height = pad * 2 + ref_h + rows * (panel_h + label_h) + (rows - 1) * gap
    canvas = Image.new('RGB', (width, height), '#ededed')
    draw = ImageDraw.Draw(canvas)
    typeface = font(36, True)

    def panel(item, label, x, y):
        draw.rectangle((x, y + label_h, x + panel_w - 1, y + label_h + panel_h - 1),
                       fill='#eeeeee', outline='#b8b8b8', width=2)
        draw.text((x + panel_w / 2, y + label_h / 2), label,
                  font=typeface, fill='#202020', anchor='mm')
        im = load_image(builder, item)
        im.thumbnail((panel_w - 6, panel_h - 6), Image.Resampling.LANCZOS)
        canvas.paste(im, (x + (panel_w - im.width) // 2,
                          y + label_h + (panel_h - im.height) // 2))
        im.close()

    if question['reference']:
        panel(question['reference'], 'ЭТАЛОН', (width-panel_w)//2, pad)
    for i, item in enumerate(ordered):
        col, row = i % 2, i // 2
        x = pad + col * (panel_w + gap)
        if i == len(ordered)-1 and len(ordered) % 2:
            x = (width-panel_w)//2
        panel(item, chr(65+i), x, pad + ref_h + row * (panel_h + label_h + gap))
    canvas.save(dest, 'JPEG', quality=94, subsampling=0, optimize=True,
                icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes())


def credit(item, label):
    rights = item.get('license') or item.get('license_url') or 'не указана'
    by = item.get('author') or 'автор не указан в каталоге'
    title = item.get('title') or item['image_id']
    source = item.get('source_url') or ''
    license_url = item.get('license_url') or ''
    return dict(label=label, image_id=item['image_id'], source=item['source'], title=title,
                author=by, license=rights, source_url=source, license_url=license_url,
                review='yes' if ('NoDerivs' in rights or rights=='не указана' or not item.get('author')
                                 and rights not in ('CC0','NGA Open Access','Public Domain')) else 'no')


def export(snapshot, out):
    raw = snapshot.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw)
    if data.get('format_version') != 1 or not data.get('frozen_utc') or not data.get('questions'):
        raise ValueError('Use a frozen question snapshot, not draft.json')
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    upload = out / 'upload'
    upload.mkdir()
    builder = Builder(output=OUTPUT)
    records, mapping, credits = [], [], []
    for number, question in enumerate(data['questions'], 1):
        options = list(question['options'])
        rng = random.Random(f'{digest}:{question["id"]}')
        rng.shuffle(options)
        filename = f'q{number:02d}.jpg'
        collage(builder, question, options, upload / filename)
        prompt = question['prompt']
        text = question['query_text']
        if text:
            prompt += '\nОписание: «' + text + '».'
        labels = [chr(65+i) for i in range(len(options))]
        qcredits = ([credit(question['reference'], 'Эталон')] if question['reference'] else [])
        qcredits += [credit(item, label) for label, item in zip(labels, options)]
        for c in qcredits:
            c['question'] = number
            credits.append(c)
        records.append(dict(number=number, id=question['id'], category=CATEGORIES[question['type']],
                            prompt=prompt, image=filename, labels=labels, image_sha256=sha(upload / filename),
                            credit_lines=[f"{c['label']}: {c['title']} — {c['author']}; {c['license']}; "
                                          + ' '.join(x for x in (c['source_url'], c['license_url']) if x)
                                          for c in qcredits]))
        mapping.append(dict(number=number, id=question['id'], type=question['type'],
                    prompt=question['prompt'], query_text=question['query_text'],
                    model_query_text_en=TRANSLATIONS.get(text, text), reference=question['reference'],
                    options=[dict(label=l, original_index=next(i for i,v in enumerate(question['options'])
                                 if v['image_id']==item['image_id']), image=item) for l,item in zip(labels, options)]))
        print(f'{number:02d}/{len(data["questions"]):02d}: {question["type"]} | {filename}', flush=True)
    json_file(upload / 'form_manifest.json', dict(format_version=1, snapshot_sha256=digest, questions=records))
    json_file(out / 'answer_mapping.json', dict(format_version=1, snapshot_sha256=digest, questions=mapping))
    with (out / 'credits_review.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=['question','label','image_id','source','title','author',
                                             'license','source_url','license_url','review'])
        writer.writeheader()
        writer.writerows(credits)
    template = ROOT / 'create_google_form.gs'
    if template.is_file():
        (out / 'create_google_form.gs').write_text(template.read_text(encoding='utf-8'), encoding='utf-8')
    else:
        print('Google Apps Script template not supplied; survey assets exported without it.', flush=True)
    print(f'Export ready: {out} | {len(records)} questions | snapshot {digest}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot', type=Path, required=True)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    digest = sha(args.snapshot)
    export(args.snapshot, args.output or OUTPUT / ('google_forms_' + digest[:12]))
