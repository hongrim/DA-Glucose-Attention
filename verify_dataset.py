"""Run: python src/verify_dataset.py --dataset data/preprocessed_dataset.csv"""
import argparse, csv, json, hashlib, math
from collections import Counter
from pathlib import Path

def main(p):
    p=Path(p)
    with p.open(encoding='utf-8',newline='') as file:
        r=csv.DictReader(file)
        cols=r.fieldnames
        assert cols[:4]==['sample_id','channel','DA_nM','Glu_mg_dL']
        features=cols[4:]
        assert len(features)==265, f'expected 265 features, got {len(features)}'
        counts=Counter(); n=0
        for row in r:
            ch=int(row['channel']); counts[ch]+=1
            assert int(row['sample_id'])==n
            assert all(math.isfinite(float(row[k])) for k in features)
            role=(ch-1)%8; group=(ch-1)//8
            assert [int(float(row[f'role_{k}'])) for k in range(8)].count(1)==1
            assert int(float(row[f'role_{role}']))==1
            assert int(float(row[f'group_{group}']))==1
            n+=1
    assert n==832, f'expected 832 samples got {n}'
    assert len(counts)==104
    print(json.dumps({'samples':n,'channels':len(counts),'features':len(features),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()},indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--dataset',default='data/preprocessed_dataset.csv')
    main(parser.parse_args().dataset)
