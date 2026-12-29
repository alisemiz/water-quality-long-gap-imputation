import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src/data_engineering'))
import research_acquisition_v2_1 as a


class AcquisitionContracts(unittest.TestCase):
    def test_quality_requires_finite_approved_empty_qualifier(self):
        self.assertTrue(all(a.flags({'value':'-1.2','approval_status':'Approved','qualifier':None}).values()))
        for value in ['NaN','Inf',None,'Ice']:
            self.assertFalse(all(a.flags({'value':value,'approval_status':'Approved','qualifier':None}).values()))
        self.assertFalse(all(a.flags({'value':'3','approval_status':'Provisional','qualifier':None}).values()))
        self.assertFalse(all(a.flags({'value':'3','approval_status':'Approved','qualifier':'EQUIP'}).values()))

    def test_finite_target_magnitudes_do_not_change_public_flags(self):
        x={'value':'0.1','approval_status':'Approved','qualifier':None}
        y={**x,'value':'-1000000000000000'}
        self.assertEqual(a.flags(x),a.flags(y))
        self.assertNotIn('value',a.flags(x))

    def test_one_complete_window_has_exact_support(self):
        result=a.count_support(a.np.ones((2880,5),bool))
        self.assertEqual(len(result),49)
        self.assertTrue(all(r['max_nonoverlap_windows']==1 for r in result))

    def test_natural_hole_is_not_filled_for_support(self):
        eligible=a.np.ones((2880,5),bool);eligible[1440,2]=False
        result=a.count_support(eligible)
        self.assertTrue(all(r['eligible_block_windows']==0 for r in result if r['pattern'] in ['single_00300','full_five_channel_blackout']))
        self.assertTrue(all(r['eligible_block_windows']==1 for r in result if r['pattern']=='single_63680'))

    def test_visible_boundaries_required(self):
        e=a.np.zeros((2880,5),bool);e[576:2304]=True
        row=next(r for r in a.count_support(e) if r['pattern']=='full_five_channel_blackout' and r['days']==18)
        self.assertEqual(row['eligible_block_windows'],1);self.assertEqual(row['boundary_supported_windows'],0)

    def test_shared_windows_are_not_independent_cells(self):
        self.assertEqual(a.packing([0,96,192,2880,2976]),2)
        self.assertEqual(a.packing([0,2880,3552],embargo=672),2)

    def test_immutable_document_rejects_different_content(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'x.json';a.write(p,{'a':1})
            with self.assertRaises(FileExistsError):a.write(p,{'a':2})

    def test_fetch_resume_hash_and_exclusive_boundary(self):
        job={'station_id':'USGS-fixture','code':'00300','series_id':'fixture','unit':'mg/l','start':'2024-01-01T00:00:00Z','end_exclusive':'2024-01-02T00:00:00Z','label':'test','kind':'candidate','protocol_sha256':'synthetic'}
        features=[{'properties':{'time':t,'value':'9','unit_of_measure':'mg/l','time_series_id':'fixture','approval_status':'Approved','qualifier':None}} for t in [job['start'],job['end_exclusive']]]
        raw=json.dumps({'features':features,'links':[]}).encode()
        with tempfile.TemporaryDirectory(dir=a.ROOT) as folder,patch.object(a,'RAW',Path(folder)),patch.object(a,'request',return_value=(raw,{'http_status':200})) as call:
            result=a.fetch_job(job);self.assertEqual(result['status'],'complete');self.assertEqual(call.call_count,1)
            a.fetch_job(job);self.assertEqual(call.call_count,1)
            props=list(a.property_iterator(job));self.assertEqual(len(props),1)
            page=a.jobpath(job)/'page_0001.json.gz';page.write_bytes(gzip.compress(b'bad'))
            result=a.fetch_job(job);self.assertEqual(result['status'],'incomplete')
            self.assertNotIn('9',result['error'])

    def test_request_rejects_unapproved_pagination_host(self):
        with self.assertRaises(ValueError):a.request('https://example.org/next')


if __name__=='__main__':unittest.main()
