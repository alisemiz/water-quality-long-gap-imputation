"""Verify historical V1 artifacts without running training, inference, or export."""
import diagnostics_four_goals_v13c as diag

ev = diag.ev
ROOT = ev.ROOT
OUT = ROOT / 'data/interim/modeling/reports/daily_convergence_v13e'


def run():
    release = ev.read(ROOT / 'dist/project_delivery_v1_release.json')
    bundle = ROOT / release['folder']
    manifest = ev.read(bundle / 'bundle_manifest.json')
    final = ROOT / 'data/interim/modeling/reports/four_arch_final_evaluation_v1'
    assert ev.sha(ROOT / release['package']) == release['package_sha256']
    assert ev.sha(bundle / 'bundle_manifest.json') == release['bundle_manifest_sha256']
    assert ev.sha(final / 'report.json') == manifest['final_evaluation_report_sha256']
    assert ev.sha(final / 'final_freeze.json') == manifest['final_freeze_sha256']
    for name, expected in manifest['file_sha256'].items():
        assert ev.sha(bundle / name) == expected, name
    export = ev.read(ROOT / 'data/interim/modeling/reports/project_delivery_export_v1/report.json')
    assert export['final_evaluation_report_sha256'] == manifest['final_evaluation_report_sha256']
    result = {'status': 'passed', 'delivery_sha256': release['package_sha256'],
              'bundle_manifest_sha256': release['bundle_manifest_sha256'],
              'final_report_sha256': manifest['final_evaluation_report_sha256'],
              'final_freeze_sha256': manifest['final_freeze_sha256'],
              'bundle_files_verified': len(manifest['file_sha256']),
              'training_final_and_export_rerun': False}
    ev.save(OUT / 'preserved_v1_audit.json', result)
    print(result)


if __name__ == '__main__':
    run()
