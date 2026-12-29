"""Physical marginal quantile application and transparent bounded-test aggregation."""
import math
from collections import defaultdict
from multistation_dataset import CHANNEL_CODES
from hybrid_quantile_pool_development_v1 import adjust_intervals, score, METRICS
from four_arch_final_contract_v1 import MODELS, METHODS


def apply_hybrid(np, components, codes, family, rules, iqrs):
    if components.shape != (len(codes),4,5) or not np.isfinite(components).all() or np.any(np.diff(components,axis=2)<0): raise ValueError('Invalid four-family quantiles')
    out=np.empty((len(codes),5),dtype='<f8')
    for code in sorted(set(codes)):
        selected=np.asarray([c==code for c in codes]); g=next(g for g in rules['groups'] if (g['window_family'],g['parameter_code'])==(family,code))
        weights=np.asarray([g['weights'][c] for c in MODELS])
        if min(weights)<.1 or not math.isclose(float(weights.sum()),1.): raise ValueError('Invalid frozen four-member weights')
        raw=np.sum(components[selected]*weights[None,:,None],axis=1)
        out[selected]=adjust_intervals(np,raw,iqrs[code],g['delta50_iqr'],g['delta90_iqr'])
        if not np.array_equal(out[selected,2],raw[:,2]): raise AssertionError('Interval adjustment changed q50')
    return out


def avg(values):
    values=[v for v in values if v is not None]
    return math.fsum(values)/len(values) if values else None


def aggregate(rows):
    grouped=defaultdict(list)
    fields=('station_id','method','window_family','pattern_id','duration','parameter_code')
    for r in rows: grouped[tuple(r[k] for k in fields)].append(r)
    strata=[]
    for key,items in sorted(grouped.items()):
        strata.append({**dict(zip(fields,key)),'selected_example_count':len(items),'available_example_count':sum(r['available'] for r in items),
            'target_cell_count':sum(r['target_cell_count'] for r in items),**{m:avg(r[m] for r in items) for m in METRICS}})
    normalized=[m for m in METRICS if m not in ('mae_raw','bias_raw')]
    macro=[{'method':method,'supported_channel_strata':sum(r['method']==method and r['nmae'] is not None for r in strata),
        **{m:avg(r[m] for r in strata if r['method']==method) for m in normalized}} for method in METHODS]
    return strata,macro


def score_cells(np, frame, quantiles, targets, available, iqrs):
    total=frame['target_cell_count']
    if (quantiles.shape!=(total,6,5) or targets.shape!=(total,) or available.shape!=(total,)
        or quantiles.dtype.str!='<f8' or targets.dtype.str!='<f8' or available.dtype!=np.uint8
        or not np.isfinite(quantiles).all() or not np.isfinite(targets).all() or np.any(np.diff(quantiles,axis=2)<0)
        or not np.all((available==0)|(available==1))): raise ValueError('Invalid final scored-cell arrays')
    for i in (0,1,3,4):
        if not np.array_equal(quantiles[:,i,:],np.repeat(quantiles[:,i,2:3],5,axis=1)): raise ValueError('Point reference contains nonconstant quantiles')
    rows=[]; offset=0
    for meta in frame['examples']:
        count=meta['masked_steps_per_channel']*len(meta['parameter_codes']); section=slice(offset,offset+count)
        codes=[c for c in CHANNEL_CODES if c in meta['parameter_codes']]*meta['masked_steps_per_channel']
        q=quantiles[section];y=targets[section];a=available[section]
        for code in sorted(set(codes)):
            mask=np.asarray([c==code for c in codes]); support=bool(np.all(a[mask]))
            if np.any(a[mask]) and not support: raise ValueError('Partial interpolation channel support')
            for i,method in enumerate(METHODS):
                usable=method!='interpolation' or support
                rows.append({'station_id':meta['station_id'],'example_id':meta['example_id'],'method':method,
                    'window_family':meta['window_family'],'pattern_id':meta['pattern_id'],'duration':meta['masked_steps_per_channel'],
                    'parameter_code':code,'overlap_cluster_id':meta['overlap_cluster_id'],'target_cell_count':int(mask.sum()),
                    'available':usable,'interpolation_common_support':support,
                    **(score(np,y[mask],q[mask,i,:],iqrs[code],probabilistic=method in ('anchor_v','four_weighted_adjusted')) if usable else dict.fromkeys(METRICS))})
        offset+=count
    if offset!=total or len(rows)!=frame['selected_channel_cases']*6: raise ValueError('Final scoring frame incomplete')
    strata,macro=aggregate(rows); _,common=aggregate([r for r in rows if r['interpolation_common_support']])
    family=[]
    for fam in ('short','medium','long'):
        for code in CHANNEL_CODES:
            for method in METHODS:
                s=[r for r in strata if (r['window_family'],r['parameter_code'],r['method'])==(fam,code,method)]
                family.append({'window_family':fam,'parameter_code':code,'method':method,**{m:avg(r[m] for r in s) for m in METRICS}})
    primary=next(r for r in macro if r['method']=='four_weighted_adjusted')
    if primary['supported_channel_strata']!=108: raise ValueError('Primary final channel strata missing')
    common_index={r['method']:r for r in common}
    contrasts=[{'method':m,'reference':'interpolation','common_support_macro_nmae_difference':
        common_index[m]['nmae']-common_index['interpolation']['nmae'] if common_index[m]['nmae'] is not None and common_index['interpolation']['nmae'] is not None else None,
        'confidence_interval_computed':False} for m in METHODS if m!='interpolation']
    summary={'contract_id':'four_arch_bounded_final_summary_v1','station_id':'USGS-11447650','role':'final_test',
        'primary':'four_weighted_adjusted','selected_masks':126,'universe_masks':46608,'target_cell_count':total,
        'macro_by_method':macro,'common_interpolation_support_macro':common,'by_family_channel':family,
        'descriptive_paired_point_contrasts':contrasts,'selected_channel_strata':108,'case_score_rows':len(rows),'stratum_score_rows':len(strata),
        'interpolation_available_channel_cases':sum(r['method']=='interpolation' and r['available'] for r in rows),
        'selected_overlap_cluster_ids':len({m['overlap_cluster_id'] for m in frame['examples']}),
        'aggregation':'Equal family/pattern/duration/channel strata, then equal examples within stratum; one final station. MAE normalized by all-five TRAIN pooled IQR.',
        'full_46608_benchmark_completed':False,'new_station_population_confidence_interval_claimed':False,'confidence_intervals_computed':False,
        'calibration_transfer_from_2k_fit3_to_20k_all5':True,'coverage_guarantee_claimed':False,
        'validation_used':False,'final_test_used':True,'post_test_refitting':False,'optimizer_steps':0}
    return rows,strata,summary


def write_report(summary):
    lines=['# Dört mimarili hibrit — sınırlı California final değerlendirmesi','',
        'Kararlar ve dört terminal checkpoint hedef erişiminden önce donduruldu. Eğitimde görülmeyen tek California istasyonunda önceden belirlenen 126 sentetik maske / 108 kanal stratum değerlendirildi. Bu 46.608 maskelik tam benchmark değildir.','',
        '| Yöntem | q50 NMAE | WIS | %50 kapsam | %90 kapsam | %90 genişlik/IQR |','|---|---:|---:|---:|---:|---:|']
    def fmt(value,percent=False):return '—' if value is None else (f'{100*value:.2f}%' if percent else f'{value:.5f}')
    for r in summary['macro_by_method']:
        lines.append('| '+r['method']+' | '+' | '.join(fmt(r[k],k.startswith('coverage')) for k in ('nmae','wis','coverage50','coverage90','width90_iqr'))+' |')
    lines.extend(['','Düşük NMAE ve WIS daha iyidir; bu iki farklı metrik doğrudan karşılaştırılmaz. İnterpolasyon yalnız iki görünür sınır bulunan örnek/kanallarda puanlanır; eşleştirilmiş karşılaştırma common-support özetindedir.',
        '', 'Belirsizlik kalibrasyonu 2.000 adımlık FIT3 modellerinden 20.000 adımlık beş-TRAIN-istasyon modellerine aktarılmıştır. Ölçülen kapsam bir alt grupta veya yeni istasyon popülasyonunda güvenilirlik garantisi değildir. Florida daha önce geliştirmede kullanılmıştır. California tek istasyondur; iki maske/stratum üzerinden CI veya geniş popülasyon iddiası yoktur.',
        '', 'Tahminler fiziksel birimdedir. Doğal eksikler ground truth yapılmadı; yalnız Approved/qualifier-boş uygun gözlemlerin sentetik blackout hedefleri kullanıldı. Dört ana üyenin tamamı en az %10 ağırlıkla katkı verir. Q-fonksiyon havuzu olasılık karışımı veya kalibre joint trajectory değildir. Test sonucuna göre model/ağırlık/delta seçilmedi veya yeniden eğitilmedi.',
        '', 'Dosyalar: summary.json, example_channel_scores.csv, stratum_scores.csv, scored_cells.npz, final_freeze.json ve forecasts_completion.json. scored_cells.npz gerçek final hedeflerini ve altı yöntemin fiziksel quantile tahminlerini içerir; sonraki bağımsız hesaplama için saklanır.'])
    return '\n'.join(lines)+'\n'
