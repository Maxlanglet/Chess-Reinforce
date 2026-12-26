import pytest
from sample_datasets import sample_records

from chess_reinforce.supervised.deduplication import WeightedPosition


@pytest.fixture(scope="module")
def records() -> list[WeightedPosition]:
    return sample_records()
