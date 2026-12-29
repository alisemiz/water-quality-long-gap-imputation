"""Post-hoc descriptive V22 tables on common event support. No model selection."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/interim/modeling/reports/expert_sensor_v22'


def write_once(path,text):
    data=text.encode('utf-8')
    if path.exists():
        if path.read_bytes()!=data:raise FileExistsError(path)
    else:path.write_bytes(data)


def run():
    source=OUT/'scores.json'
    scores=json.loads(source.read_text(encoding='utf-8'))
    weights=json.loads((OUT/'frozen_weights.json').read_text(encoding='utf-8'))
    methods=('selected','full_four','seasonal_var')
    rows={}
    for r in scores['rows']:
        if r['scenario']=='single' and r['method'] in methods:
            rows[(r['station'],r['window'],r['fraction'],r['method'])]=r
    paired=[]
    for method in methods[:2]:
        for metric in ('high_event_f1','low_event_f1'):
            by=defaultdict(list);total=0
            for (station,w,frac,name),r in rows.items():
                if name!=method:continue
                total+=1;baseline=rows[(station,w,frac,'seasonal_var')]
                a,b=r[metric],baseline[metric]
                if a is not None and b is not None:by[station].append((a,b))
            if by:
                a,b=np.mean([np.mean(v,axis=0) for v in by.values()],axis=0)
                paired.append({'method':method,'metric':metric,'hybrid':float(a),'var':float(b),
                    'common_blocks':sum(map(len,by.values())),'total_blocks':total,'stations':len(by)})
    summary={(r['fraction'],r['method']):r['nmae'] for r in scores['by_fraction']
             if r['scenario']=='single' and r['method'] in methods}
    sha=hashlib.sha256(source.read_bytes()).hexdigest()
    result={'scope':'Post-hoc descriptive common-defined F1 blocks. No refitting or parameter selection.',
            'scores_sha256':sha,'paired_events':paired}
    write_once(OUT/'posthoc_support.json',json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    lines=['# V22 ek değerlendirme','','Bu inceleme skorlar görüldükten sonra hazırlandı. Ağırlıklar değiştirilmedi.','',
           '## Kesinti oranına göre oksijen nMAE','','| Kesinti | Seçili | Dört uzmanlı | VAR |',
           '|---|---:|---:|---:|']
    for frac in sorted({f for f,_ in summary}):
        lines.append(f"| %{round(frac*100)} | "+' | '.join(f'{summary[frac,m]:.4f}' for m in methods)+' |')
    lines+=['','## Ortak tanımlı olay blokları','','| Model | Olay | Ortak blok | İstasyon | Model F1 | VAR F1 |',
            '|---|---|---:|---:|---:|---:|']
    for r in paired:
        label='Yüksek' if r['metric']=='high_event_f1' else 'Düşük'
        lines.append(f"| {r['method']} | {label} | {r['common_blocks']}/{r['total_blocks']} | {r['stations']} | "
                     f"{r['hybrid']:.4f} | {r['var']:.4f} |")
    lines+=['','F1 her iki yöntemde tanımlı bloklarda hesaplandı. Önce istasyon içi, sonra istasyonlar arası ortalama alındı.','',
            '## Yorum','',
            'Dört uzmanlı aday VAR’a yakın bir nokta hatası verdi. Birincil başarı eşiğini geçen aday olarak seçilmedi. '
            'Uzman çıkarma aralıkları tek tek katkılar için belirsizlik içeriyor.',
            'Sensör görünürlüğü sonuçları oksijen tahmininde bilgi katkısını ölçüyor. '
            'Nehir süreçlerinin nedensel etkisi bu deneyden çıkarılamaz.',
            'Yeni bir deney tasarlanırsa V22 istasyonları geliştirme kapsamına alınmalı ve yeni bir doğrulama kümesi ayrılmalı.',
            '',f'Kaynak skor SHA-256: `{sha}`','']
    write_once(ROOT/'docs/modeling/CEVRE_PRO_V22_EK_SONUCLAR.md','\n'.join(lines))
    print('V22 post-hoc tables saved')


if __name__=='__main__':run()
