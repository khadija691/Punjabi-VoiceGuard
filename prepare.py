import argparse,tarfile
from pathlib import Path
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('--dest',default='data/source');a=p.parse_args();dest=Path(a.dest);dest.mkdir(parents=True,exist_ok=True)
    with tarfile.open(a.archive,'r:gz') as t:t.extractall(dest,filter='data')
    print('Extracted locally. Read the dataset LICENCE.md; never commit the dataset.')
