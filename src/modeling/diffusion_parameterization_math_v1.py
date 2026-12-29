"""Shared scalar/tensor algebra; a=sqrt(alpha_bar), b=sqrt(1-alpha_bar).

The v target changes the loss weighting relative to epsilon prediction.
It is a development hypothesis, not a claim of improved imputation accuracy.
"""


def native_target(clean, noise, a, b, prediction_type):
    if prediction_type == 'epsilon': return noise
    if prediction_type == 'v': return a * noise - b * clean
    raise ValueError('prediction_type must be epsilon or v')


def epsilon_from_native(state, prediction, a, b, prediction_type):
    if prediction_type == 'epsilon': return prediction
    if prediction_type == 'v': return b * state + a * prediction
    raise ValueError('prediction_type must be epsilon or v')


def x0_from_native(state, prediction, a, b, prediction_type):
    if prediction_type == 'epsilon': return (state - b * prediction) / a
    if prediction_type == 'v': return a * state - b * prediction
    raise ValueError('prediction_type must be epsilon or v')
