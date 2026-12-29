"""Post-hoc descriptive tables for V24. No fitting or model selection."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/interim/modeling/reports/context_validation_v24'


def write_once(path,text):
    data=text.encode('utf-8')
    if path.exists():
        if path.read_bytes()!=data:raise FileExistsError(path)
    else:path.write_bytes(data)


def run():
    p=OUT/'scores.json';s=json.loads(p.read_text(encoding='utf-8'))
    methods=('context','fixed_four','seasonal_var')
    rows={(r['station'],r['window'],r['fraction'],r['method']):r for r in s['rows']
          if r['scenario']=='single' and r['method'] in methods}
    events=[]
    for method in methods[:2]:
        for metric in ('high_event_f1','low_event_f1'):
            by=defaultdict(list);total=0
            for (station,w,frac,name),r in rows.items():
                if name!=method:continue
                total+=1;b=rows[station,w,frac,'seasonal_var'][metric];a=r[metric]
                if a is not None and b is not None:by[station].append((a,b))
            if by:
                a,b=np.mean([np.mean(v,axis=0) for v in by.values()],axis=0)
                events.append({'method':method,'metric':metric,'model_f1':float(a),'var_f1':float(b),
                    'common_blocks':sum(map(len,by.values())),'total_blocks':total,'stations':len(by)})
    fractions={(r['fraction'],r['method']):r['nmae'] for r in s['by_fraction']
               if r['scenario']=='single' and r['method'] in methods}
    weights=[]
    for scenario in sorted({r['scenario'] for r in s['gates']}):
        by=defaultdict(list)
        for r in s['gates']:
            if r['scenario']==scenario:by[r['station']].append(r['weights'])
        station_means=np.array([np.mean(v,axis=0) for v in by.values()])
        weights.append({'scenario':scenario,'mean':station_means.mean(axis=0).tolist(),
                        'station_min':station_means.min(axis=0).tolist(),
                        'station_max':station_means.max(axis=0).tolist()})
    result={'scope':'Post-hoc descriptive common-support event scores and weight summaries. No refitting.',
            'scores_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'events':events,'weights':weights}
    write_once(OUT/'posthoc_support.json',json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    lines=['# V24 ek değerlendirme','','Bu tablolar sonuçlar görüldükten sonra hazırlandı. Ağırlıklar değiştirilmedi.','',
           '## Kesinti oranı','','| Kesinti | Bağlamlı | Sabit dört uzman | VAR |','|---|---:|---:|---:|']
    for frac in sorted({f for f,_ in fractions}):
        lines.append(f"| %{round(frac*100)} | "+' | '.join(f'{fractions[frac,m]:.4f}' for m in methods)+' |')
    lines+=['','## Ortak tanımlı olay blokları','','| Model | Olay | Ortak blok | İstasyon | Model F1 | VAR F1 |',
            '|---|---|---:|---:|---:|---:|']
    for r in events:
        label='Yüksek' if r['metric']=='high_event_f1' else 'Düşük'
        lines.append(f"| {r['method']} | {label} | {r['common_blocks']}/{r['total_blocks']} | {r['stations']} | "
                     f"{r['model_f1']:.4f} | {r['var_f1']:.4f} |")
    lines+=['','F1 yalnız her iki yöntemde tanımlı bloklarda karşılaştırıldı. İstasyonlar eşit ağırlıklıdır.','',
            '## Ortalama ağırlıklar','','Sıra VAR, TCN, residual-v, BiGRU ve Transformer şeklindedir.','']
    for r in weights:
        lines.append(f"| {r['scenario']} | "+' | '.join(f'{x:.3f}' for x in r['mean'])+' |')
    lines+=['','Ağırlıklar betimseldir ve uzmanların bağımsız katkısını kanıtlamaz.',
            '',f"Kaynak SHA-256: `{result['scores_sha256']}`",'']
    at=lines.index('Sıra VAR, TCN, residual-v, BiGRU ve Transformer şeklindedir.')+1
    lines[at:at]=['','| Koşul | VAR | TCN | residual-v | BiGRU | Transformer |',
                  '|---|---:|---:|---:|---:|---:|']
    write_once(ROOT/'docs/modeling/CEVRE_PRO_V24_EK_SONUCLAR.md','\n'.join(lines))
    print('V24 post-hoc tables saved')


if __name__=='__main__':run()
