import os
import sys

import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
BENCH = os.path.join(ROOT, "benchmarks")
CKPT = os.path.join(ROOT, "ckpt")
torch.set_num_threads(4)


def pytest_configure(config):
    config.addinivalue_line("markers", "data: needs benchmarks/ (downloaded by setup.sh)")
    config.addinivalue_line("markers", "ckpt: needs ckpt/ (downloaded by setup.sh)")


@pytest.fixture(scope="session")
def bench_dir():
    if not os.path.isdir(BENCH):
        pytest.skip("benchmarks/ not downloaded")
    return BENCH


@pytest.fixture(scope="session")
def ckpt_dir():
    if not os.path.isfile(os.path.join(CKPT, "16_final", "16_final.pth")):
        pytest.skip("ckpt/ not downloaded")
    return CKPT


def random_dims(n, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(1, 5, (n, 3), generator=g).float() / 10.0
