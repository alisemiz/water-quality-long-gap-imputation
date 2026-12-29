"""Describe paired event support and expert weights after the frozen V21 evaluation."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'data/interim/modeling/reports/reliability_event_v21'


def main():
    source = OUT / 'final_scores.json'
    scores = json.loads(source.read_text(encoding='utf-8'))
    methods = ('reliable_event', 'seasonal_var', 'v20a', 'interpolation', 'equal_four')
    rows = defaultdict(dict)
    for row in scores['rows']:
        if row['method'] in methods:
            key = tuple(row[k] for k in ('station', 'window', 'fraction', 'scenario', 'channel'))
            rows[key][row['method']] = row
    paired = []
    for scenario, channel in sorted({(k[3], k[4]) for k in rows}):
        for metric in ('high_event_f1', 'low_event_f1'):
            for baseline in methods[1:]:
                by_station = defaultdict(list)
                total = 0
                for key, values in rows.items():
                    if key[3:] != (scenario, channel):
                        continue
                    total += 1
                    a = values.get('reliable_event', {}).get(metric)
                    b = values.get(baseline, {}).get(metric)
                    if a is not None and b is not None:
                        by_station[key[0]].append((a, b))
                if by_station:
                    a, b = np.mean([np.mean(v, axis=0) for v in by_station.values()], axis=0)
                    paired.append({'scenario': scenario, 'channel': channel, 'metric': metric,
                                   'baseline': baseline, 'common_blocks': sum(map(len, by_station.values())),
                                   'total_blocks': total, 'stations': len(by_station),
                                   'hybrid_f1': float(a), 'baseline_f1': float(b), 'difference': float(a-b)})
    gates = defaultdict(list)
    for row in scores['gates']:
        gates[(row['scenario'], row['channel'])].append(row)
    weights = []
    for (scenario, channel), group in sorted(gates.items()):
        by_station = defaultdict(list)
        for row in group:
            by_station[row['station']].append(row['weights'])
        weights.append({'scenario': scenario, 'channel': channel,
                        'mean_weights': np.mean([np.mean(v, axis=0) for v in by_station.values()], axis=0).tolist(),
                        'fallback_blocks': sum(r['fallback'] for r in group), 'blocks': len(group)})
    flags = defaultdict(lambda: {'flags': 0, 'points': 0})
    for row in scores['physical']:
        key = (row['scenario'], row['channel'])
        flags[key]['flags'] += row['flags']
        flags[key]['points'] += row['n']
    import hashlib
    result = {'scope': 'Post-hoc descriptive comparison on common defined F1 blocks. '
              'Nested masks repeat points. No parameter selection or refitting.',
              'scores_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'paired_events': paired, 'weights': weights,
              'physical': [{'scenario': k[0], 'channel': k[1], **v} for k, v in sorted(flags.items())]}
    dest = OUT / 'posthoc_support.json'
    content = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if dest.exists() and dest.read_text(encoding='utf-8') != content:
        raise FileExistsError(dest)
    dest.write_text(content, encoding='utf-8')
    def fmt(value):
        return 'tanımsız' if value is None else f'{value:.4f}'

    lines = ['# V21 ek sonuçlar', '',
             'Bu ek inceleme sonuçlar görüldükten sonra hazırlanmıştır. Parametreler değiştirilmedi.', '',
             '## Ortak tanımlı olay blokları', '',
             'Tek kanallı çözünmüş oksijen için hibrit ve VAR F1 değerleri aynı bloklarda hesaplandı.', '',
             '| Olay | Ortak blok | İstasyon | Hibrit | VAR |', '|---|---:|---:|---:|---:|']
    for r in paired:
        if (r['scenario'], r['channel'], r['baseline']) == ('single', '00300', 'seasonal_var'):
            label = 'Yüksek' if r['metric'] == 'high_event_f1' else 'Düşük'
            lines.append(f"| {label} | {r['common_blocks']}/{r['total_blocks']} | {r['stations']} | "
                         f"{fmt(r['hybrid_f1'])} | {fmt(r['baseline_f1'])} |")
    lines += ['', 'Her iki yöntemde F1 tanımlı olduğunda blok karşılaştırmaya girer. '
              'Ortalamalar önce istasyon içinde, ardından istasyonlar arasında alınır.', '',
              '## Tüm kanallar gizliyken nokta hatası', '',
              '| USGS kanal kodu | Hibrit nMAE | VAR nMAE |', '|---|---:|---:|']
    for channel in sorted({r['channel'] for r in scores['summary'] if r['scenario'] == 'all_hidden'}):
        methods_by_name = {r['method']: r for r in scores['summary']
                           if r['scenario'] == 'all_hidden' and r['channel'] == channel}
        lines.append(f"| {channel} | {fmt(methods_by_name['reliable_event']['nmae'])} | "
                     f"{fmt(methods_by_name['seasonal_var']['nmae'])} |")
    lines += ['', '## Yalnız oksijen için olay ve yayılım', '',
              '| Ölçüt | Hibrit | VAR |', '|---|---:|---:|']
    primary = {r['method']: r for r in scores['summary']
               if r['scenario'] == 'single' and r['channel'] == '00300'}
    for key, label in [('dip_time_hours', 'Dip zamanı hatası (saat)'),
                       ('high_duration_hours', 'Yüksek olay süre hatası (saat)'),
                       ('low_duration_hours', 'Düşük olay süre hatası (saat)'),
                       ('variance_error', 'Varyans mutlak hatası'), ('variance_ratio', 'Varyans oranı')]:
        lines.append(f"| {label} | {fmt(primary['reliable_event'][key])} | {fmt(primary['seasonal_var'][key])} |")
    lines += ['', '## Yorum', '',
              'Tüm kanallar gizliyken nMAE ve ortak destekli korelasyon hatası VAR’a göre daha düşüktür. '
              'Bu sonuç sensörlerin tek tek nedensel katkısını göstermez. V21, eşleştirilmiş kanal çıkarma deneyi içermiyor.',
              'Tek kanallı oksijende dört sinir ağı uzmanından herhangi biri çıkarıldığında ortalama nMAE azalır. '
              'Dolayısıyla dört uzmanın birlikte üstünlüğü bu deneyde doğrulanmadı.',
              'Yeni bir çalışma için öncelik, görünür boşluklardan güvenilirlik seçimini iyileştirmek ve '
              'kanal çıkarma karşılaştırmalarını yeni istasyonlarda önceden tanımlamaktır.', '',
              'Kaynak skor SHA-256: `' + result['scores_sha256'] + '`', '']
    doc = ROOT / 'docs/modeling/CEVRE_PRO_V21_EK_SONUCLAR.md'
    markdown = '\n'.join(lines)
    if doc.exists() and doc.read_text(encoding='utf-8') != markdown:
        raise FileExistsError(doc)
    doc.write_text(markdown, encoding='utf-8')
    print('V21 common-support supplement saved', dest)


if __name__ == '__main__':
    main()
