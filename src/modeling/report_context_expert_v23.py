"""Audit and summarize exploratory V23 nested station validation."""
from pathlib import Path

import numpy as np

import context_expert_v23 as m


def run():
    ev=m.ev;cfg=ev.read(m.CFG);r=ev.read(m.OUT/'frozen_gate.json')
    assert ev.read(m.OUT/'plan.json')['bindings']==m.bindings()
    assert r['plan']==ev.sha(m.OUT/'plan.json')
    seen=set()
    for k,h in enumerate(r['folds']):
        p=m.OUT/f'fold_{k}.json';assert ev.sha(p)==h
        fold=ev.read(p);held=set(fold['held']);train=set(fold['training'])
        assert not held&train and not held&seen and held|train==set(r['stations'])
        seen.update(held)
        assert fold['selected']==min(range(len(fold['options'])),
            key=lambda i:(fold['inner_objectives'][i],-fold['options'][i][1],fold['options'][i][0]))
    assert seen==set(r['stations'])==set(r['nested_scores'])
    w=m.weights(np.zeros(len(m.FEATURE_NAMES),dtype=np.float32),r['gate'],cfg)
    assert np.isclose(w.sum(),1) and np.all(w[1:]>=cfg['neural_floor']-1e-10)
    ids=sorted(seen)
    scores={'nested':r['nested_scores'],**r['baseline_scores']}
    metrics={k:float(np.mean([v[s][0] for s in ids])) for k,v in scores.items()}
    rng=np.random.default_rng(cfg['seed']);ix=rng.integers(0,len(ids),(10000,len(ids)))
    contrasts={}
    for name in ('var','fixed_four'):
        delta=np.array([scores[name][s][0]-scores['nested'][s][0] for s in ids])
        contrasts[name]={'mean':float(delta.mean()),'positive':int((delta>0).sum()),
            'ci95':np.quantile(delta[ix].mean(axis=1),[.025,.975]).tolist()}
    lines=['# V23 bağlama duyarlı hibrit geliştirmesi','',
        f"{len(ids)} istasyon V21 ve V22 geliştirme verisinden kullanıldı. Dört dış istasyon katı ve üç iç kat ile seçim denetlendi.",
        '', '| Yöntem | İstasyon dengeli nMAE |','|---|---:|']
    for k in ('var','fixed_four','nested'):lines.append(f'| {k} | {metrics[k]:.5f} |')
    lines+=['','## Eşlenik farklar','',
        'Pozitif fark bağlama duyarlı iç seçim yönteminin daha düşük hatasını gösterir.']
    for k,c in contrasts.items():
        lines.append(f"- {k}: {c['mean']:.5f}, %95 aralık [{c['ci95'][0]:.5f}, {c['ci95'][1]:.5f}], "
                     f"{c['positive']}/{len(ids)} istasyon.")
    lines+=['','## Dondurulan aday','',
        f"Özellik kümesi {r['gate']['kind']}, düzenlileştirme {r['gate']['reg']}. "
        f"Dört sinir ağının her birine en az %{100*cfg['neural_floor']:.0f} ağırlık ayrılır.",
        'Ağırlıklar görünür sensörler, oksijen sınırları ve uzman tahminlerinin ayrışmasından hesaplanır. '
        'Eğitimde 128 eşit aralıklı nokta ve uç noktalar kullanıldı. Doğrulamada tüm uygun hedefler puanlandı.',
        'İç içe CV, geçmişte incelenmiş istasyonlar üzerindedir. V24 yeni istasyon değerlendirmesi ayrıca gereklidir.',
        '', 'V23 kat ve ağırlık denetimi geçti.','']
    doc=m.ROOT/'docs/modeling/CEVRE_PRO_V23_BAGLAM_GELISTIRME.md'
    from report_expert_sensor_v22 import write_text
    write_text(doc,'\n'.join(lines))
    ev.save(m.OUT/'verification.json',{'status':'passed','stations':len(ids),'gate':ev.sha(m.OUT/'frozen_gate.json'),
        'report':ev.sha(doc),'metrics':metrics,'contrasts':contrasts})
    print('V23 report and audit complete',metrics,flush=True)


if __name__=='__main__':run()
