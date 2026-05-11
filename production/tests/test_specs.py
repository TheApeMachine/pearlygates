from pearlygates.specs import BENCHMARK_SUITE, by_id


def test_australia_corrected_to_canberra():
    spec = by_id(BENCHMARK_SUITE, 'geo_australia')
    assert spec.target_token == ' Canberra'


def test_ids_are_unique():
    ids = [spec.id for spec in BENCHMARK_SUITE]
    assert len(ids) == len(set(ids))
