"""Recompute held-out R2 / RMSE from exported prediction CSV."""
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error


def evaluate(path):
    df = pd.read_csv(path)
    result = {}
    for name, prefix in [('DA','DA'), ('Glu','Glu')]:
        unit = 'nM' if name == 'DA' else 'mg_dL'
        actual = df[f'{prefix}_actual_{unit}']
        pred = df[f'{prefix}_predicted_{unit}']
        result[name + '_R2'] = float(r2_score(actual, pred))
        result[name + '_RMSE_' + unit] = float(np.sqrt(mean_squared_error(actual, pred)))
    return result

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions', required=True)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.predictions), indent=2))
