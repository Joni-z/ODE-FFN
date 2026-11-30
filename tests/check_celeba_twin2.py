"""CPU proof and bounded CUDA timing for the width-2048 low-rank twin."""
from check_celeba_twin import EXISTING, main

BASE = '255fe2bdc07aaae1504320310eaf8fd84a24e911'
CASES = [*EXISTING, ('diag_linear', 1), ('isru', 8)]

if __name__ == '__main__':
    main('twin2', 'lowrank_linear', BASE, CASES, __file__)
