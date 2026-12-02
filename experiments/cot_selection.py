"""Sample complete temporal Train parents before shortlists or CoT generation."""
import argparse
from pathlib import Path
from agent_simulation.datasets.population_sampling import prepare_population, DEFAULT_SAMPLING_RELEASE

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path)
    p.add_argument('--dataset',type=Path,default=Path('result/lite-full-training-20261126/sft'))
    p.add_argument('--catalog',type=Path,default=Path('data/kuaisearch/lite/source/catalog'))
    p.add_argument('--output',type=Path,default=DEFAULT_SAMPLING_RELEASE)
    prepare_population(p.parse_args())

if __name__=='__main__':
    main()
