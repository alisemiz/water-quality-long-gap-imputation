"""Run the frozen V3 evaluator with portable forecast manifest paths on Windows.

The original preparation/inference script and its protocol hash remain unchanged.
"""
from pathlib import Path
import hybrid_development_v3 as experiment

original_read = experiment.read


def read_portable(path):
    result = original_read(path)
    if Path(path).name == 'forecast_hashes.json':
        return {Path(name).as_posix(): digest for name, digest in result.items()}
    return result


if __name__ == '__main__':
    experiment.read = read_portable
    experiment.evaluate(experiment.read(experiment.CFG))
