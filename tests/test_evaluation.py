from visionops.evaluation import count_error_report


def test_count_error_mae_mape_bias():
    report = count_error_report(
        predicted=[{"in": 16, "out": 4}, {"in": 10, "out": 10}],
        expected=[{"in": 15, "out": 5}, {"in": 10, "out": 8}],
    )
    assert report["mae"] == 1.0
    assert report["bias"] == 0.5
    assert round(report["mape_percent"], 2) == 12.92
    assert report["samples"] == 2

def test_count_error_zero_expected_is_not_division_by_zero():
    report = count_error_report([{"in": 1}], [{"in": 0}])
    assert report["mape_percent"] is None
    assert report["mae"] == 1.0
