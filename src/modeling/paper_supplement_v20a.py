"""Post-evaluation V20a descriptions on matched support. No model selection."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import reliability_hybrid_v20a as v
import paper_evidence_v19 as paper

ev=v.ev
OUT=v.OUT
DOC=v.ROOT/'docs/modeling/CEVRE_PRO_V20A_MAKALE_TANI_EKI.md'


def run():
    assert ev.read(OUT/'verification.json')['status']=='passed'
    scores=ev.read(OUT/'final_scores.json')
    _,centers,scales=ev.forecast.v7.environment();floor=-centers/scales
    groups=v.prepared(v.read_cases('final'),floor)
    params=ev.read(OUT/'frozen_gate.json')['parameters'];static,_=v.static_weights()
    cases=defaultdict(dict)
    methods=('reliable_hybrid','seasonal_var','interpolation','fixed_v15b')
    for (scenario,ch),gs in groups.items():
        if scenario!='all_hidden':continue
        for g in gs:
            preds,_=v.predictions(g,ch,scenario,params[f'{scenario}|{ch}'],static[f'{ch}|{scenario}']['four_plus_var'],floor)
            cases[(g['station'],g['window'],g['fraction'])][ch]=(g['y'],preds)
    rel=[];support=0
    for (station,wid,frac),channels in cases.items():
        for a,b in combinations(range(5),2):
            for lag in (-4,-1,0,1,4):
                n=len(channels[a][0]);ia=np.arange(max(0,-lag),min(n,n-lag));ib=ia+lag
                ya=channels[a][0][ia];yb=channels[b][0][ib]
                ok=np.isfinite(ya)&np.isfinite(yb);ia=ia[ok];ib=ib[ok]
                truth=ev.corr(ya[ok],yb[ok],48)
                estimates={m:ev.corr(channels[a][1][m][ia],channels[b][1][m][ib],48) for m in methods}
                if truth is None or any(x is None for x in estimates.values()):continue
                support+=1
                for m,x in estimates.items():
                    rel.append({'station':station,'window':wid,'fraction':frac,'pair':ev.CODES[a]+'_'+ev.CODES[b],
                                'lag':lag,'method':m,'error':abs(x-truth)})
    summary=ev.summarize(rel,('method',),('error',))
    station_rel=defaultdict(lambda:defaultdict(list))
    for r in rel:station_rel[r['station']][r['method']].append(r['error'])
    delta=np.array([np.mean(s['seasonal_var'])-np.mean(s['reliable_hybrid']) for s in station_rel.values()])
    rng=np.random.default_rng(20270120);ix=rng.integers(0,len(delta),size=(10000,len(delta)))
    ci=np.quantile(delta[ix].mean(axis=1),[.025,.975]).tolist()
    events=[]
    rows={(r['station'],r['window'],r['fraction'],r['method']):r for r in scores['rows']
          if r['scenario']=='single' and r['channel']=='00300' and r['method'] in methods}
    for key in sorted({k[:3] for k in rows}):
        for field in ('high_event_f1','low_event_f1'):
            a=rows[(*key,'reliable_hybrid')][field];b=rows[(*key,'seasonal_var')][field]
            if a is None or b is None:continue
            events.append({'station':key[0],'window':key[1],'fraction':key[2],
                           'event':field,'hybrid':a,'var':b,'delta':a-b})
    event_summary=ev.summarize(events,('event',),('hybrid','var','delta'))
    primary=next(r for r in scores['contrasts'] if r['scenario']=='single' and r['channel']=='00300' and r['baseline']=='seasonal_var')
    ev.save(OUT/'matched_support_supplement.json',{'script':ev.sha(Path(__file__)),
        'scores':ev.sha(OUT/'final_scores.json'),'common_correlation_cases':support,
        'correlation_summary':summary,'correlation_difference_95':ci,'event_summary':event_summary,
        'scope':'Post-evaluation matched-support description. No model fitting or station exclusion.'})
    lines=['# V20a makale için eşleştirilmiş tanı eki','',
        'Bu ek, dondurulmuş V20a sonuçlarının sonradan yapılan betimsel incelemesidir. Parametreler ve istasyonlar değişmedi.',
        f"Birincil VAR karşılaştırmasında {primary['wins']}/{primary['stations']} istasyonda kazanım görüldü.",
        '', '## Ortak destekli çapraz ilişkiler','',
        f'{support} blok, kesinti, kanal çifti ve gecikme birleşimi tüm yöntemlerde geçerliydi.',
        '', '| Yöntem | Korelasyon mutlak hatası |','|---|---:|']
    lines += [f"| {r['method']} | {r['error']:.4f} |" for r in summary]
    lines += ['',f'VAR eksi hibrit istasyon farkının %95 betimsel aralığı [{ci[0]:.4f}, {ci[1]:.4f}].',
        '', '## Ortak tanımlı olay F1','', '| Olay | Hibrit | VAR | Fark |','|---|---:|---:|---:|']
    lines += [f"| {r['event']} | {r['hybrid']:.4f} | {r['var']:.4f} | {r['delta']:.4f} |" for r in event_summary]
    lines += ['', 'F1 karşılaştırması her iki yöntemde de tanımlı olan bloklarla sınırlıdır. İstasyonlar arası bağımlılık kalabilir.',
        'Ayrıntılı yöntem ve başarı ölçütleri [ana raporda](CEVRE_PRO_V20A_GUVENILIRLIK_DOGRULAMA.md) yer alır.','']
    paper.write_text(DOC,'\n'.join(lines))
    print('V20a matched-support supplement complete')


if __name__=='__main__':run()
