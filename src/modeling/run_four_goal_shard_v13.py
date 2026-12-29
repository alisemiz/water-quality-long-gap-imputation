"""Compute the last three windows while the main V13 runner handles earlier ones.

The main runner verifies receipts and assembles the complete hash manifest.
Only use while it is still processing windows preceding this shard.
"""
import argparse

import four_goal_forecasts_v13 as forecast


def run():
    original_cases, original_save = forecast.cases, forecast.save
    plan = forecast.read(forecast.OUT / 'plan.json')
    windows = [w['id'] for w in plan['windows']]
    selected = windows[-3:][::-1]

    def shard_cases(cfg, manifest):
        for wid in selected:
            for case in original_cases(cfg, manifest):
                if case[0]['id'] == wid:
                    yield case

    def shard_save(path, value):
        if path == forecast.OUT / 'forecast_hashes.json':
            original_save(forecast.OUT / 'last_three_shard_receipt.json', {
                'windows': selected, 'files': value['files'],
                'manifest_sha256': value['manifest_sha256']})
        else:
            original_save(path, value)

    forecast.cases, forecast.save = shard_cases, shard_save
    forecast.infer()


if __name__ == '__main__':
    run()
