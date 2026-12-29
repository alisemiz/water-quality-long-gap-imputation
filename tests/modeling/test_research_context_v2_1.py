import json
import sys
import tempfile
import unittest
from datetime import timedelta,datetime,timezone
from pathlib import Path
from unittest.mock import patch,MagicMock

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src/data_engineering'))
import research_context_audit_v2_1 as c
import research_acquisition_v2_1 as a


class ContextContracts(unittest.TestCase):
    def test_missing_sentinel_not_zero(self):
        for s in ['',None,'-9999','nan','inf']:self.assertIsNone(c.number(s))
        self.assertEqual(c.number('0'),0)

    def test_source_aware_quality_and_gross_pressure(self):
        self.assertEqual(c.quality_grade('343','4','station_level_pressure'),'gross_only')
        self.assertEqual(c.quality_grade('223','4','station_level_pressure'),'excluded')
        self.assertEqual(c.quality_grade('223','1','station_level_pressure'),'strict')
        self.assertEqual(c.quality_grade('382','','precipitation_15_minute'),'strict')
        for qc in ['X','N','A','M','Q']:
            self.assertEqual(c.quality_grade('382',qc,'precipitation'),'excluded')

    def test_assumed_zero_and_unknown_accumulations_excluded(self):
        for mc in ['Z','g','24','E','I']:
            self.assertEqual(c.quality_grade('382','','precipitation',mc),'excluded')
        self.assertEqual(c.quality_grade('343','5','precipitation','T'),'strict')

    def test_running_rain_last_not_sum_or_last_good(self):
        rows=[{'observed_at_utc':'2024-01-01T13:'+m+':00+00:00','value':v,'quality_grade':q}
              for m,v,q in [('15',16.5,'strict'),('35',43.2,'strict'),('55',47.2,'excluded')]]
        last=c.last_hourly(rows)
        self.assertEqual(len(last),1);self.assertEqual(last[0]['value'],47.2)
        self.assertEqual(last[0]['quality_grade'],'excluded')
        self.assertEqual(c.last_hourly(rows+rows[-1:]),[])

    def test_asof_never_future_and_stale_is_missing(self):
        result=c.asof_indices(c.np.array([100,200]),c.np.array([99,100,150,200,5601]))
        self.assertEqual(result.tolist(),[-1,0,0,1,-1])
        self.assertEqual(c.asof_indices(c.np.array([],dtype=int),c.np.array([0])).tolist(),[-1])

    def test_sea_level_pressure_not_a_feature(self):
        self.assertIn('station_level_pressure',c.WEATHER_VARS)
        self.assertNotIn('sea_level_pressure',c.WEATHER_VARS)
        self.assertNotIn('altimeter',c.WEATHER_VARS)

    def test_missing_breaks_minimum_six_hour_event(self):
        x=c.np.zeros(50);x[10:34]=10;ok=c.np.ones(50,bool)
        self.assertEqual(len(c.episodes(x,ok,5)),1)
        ok[22]=False
        self.assertEqual(c.episodes(x,ok,5),[])

    def test_episode_transitive_group_and_peak(self):
        x=c.np.zeros(160);ok=c.np.ones(160,bool)
        x[5:30]=10;x[40:65]=12;x[75:100]=11;x[130:155]=14
        out=c.episodes(x,ok,5,merge_steps=10)
        self.assertEqual(len(out),2);self.assertEqual(out[0]['segments'],3)
        self.assertEqual(out[0]['peak'],40);self.assertEqual(out[0]['exceedance_cells'],75)
        self.assertFalse(out[0]['censored'])

    def test_censoring_at_missing_boundary(self):
        x=c.np.zeros(40);x[5:30]=8;ok=c.np.ones(40,bool);ok[4]=False
        self.assertTrue(c.episodes(x,ok,5)[0]['censored'])

    def test_future_cooldown_prevents_http_request(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(a,'OUT',Path(folder)):
            a.write(Path(folder)/'backoff_api_waterdata_usgs_gov.json',{'not_before_utc':(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat()})
            with patch.object(a.urllib.request,'urlopen') as urlopen:
                with self.assertRaises(RuntimeError):a.request('https://api.waterdata.usgs.gov/ogcapi/v1/collections/continuous/items')
                urlopen.assert_not_called()

    def test_existing_key_only_official_usgs_header_not_receipt(self):
        response=MagicMock();response.read.return_value=b'{}';response.headers={};response.status=200
        response.__enter__.return_value=response
        with tempfile.TemporaryDirectory() as folder,patch.object(a,'OUT',Path(folder)),patch.dict(a.os.environ,{'USGS_API_KEY':'synthetic-test-only'}),patch.object(a.urllib.request,'urlopen',return_value=response) as call:
            _,receipt=a.request('https://api.waterdata.usgs.gov/ogcapi/v1/collections/continuous/items')
            self.assertEqual(call.call_args.args[0].get_header('X-api-key'),'synthetic-test-only')
            self.assertNotIn('synthetic-test-only',json.dumps(receipt))
            a.request('https://www.ncei.noaa.gov/example')
            self.assertIsNone(call.call_args.args[0].get_header('X-api-key'))


if __name__=='__main__':unittest.main()
