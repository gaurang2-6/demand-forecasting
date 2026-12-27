import pandas as pd

from demand import report


def fold_metrics(wape_by_model):
    rows = [{"model": m, "fold_start": pd.Timestamp("2017-01-02") + pd.Timedelta(days=91 * i), "wape": w}
            for m, ws in wape_by_model.items() for i, w in enumerate(ws)]
    return pd.DataFrame(rows)


def stock(days_and_service):
    rows = [{"model": m, "target_service": 0.95, "safety_stock_units": d * 100, "safety_stock_days": d,
             "cycle_service_level": c, "fill_rate": 0.99, "avg_leftover_units": 0.0, "lost_units": 0.0}
            for m, (d, c) in days_and_service.items()]
    return pd.DataFrame(rows)


FOLDS = {"seasonal_naive": [0.3, 0.3], "weekday_average": [0.3, 0.3]}
STOCK = {"seasonal_naive": (0.5, 0.80), "weekday_average": (2.3, 1.0)}


def test_backtest_title_names_prophet_when_it_wins_every_quarter():
    fm = fold_metrics({**FOLDS, "lightgbm": [0.2, 0.2], "prophet": [0.1, 0.1]})
    title = report.backtest_title(fm)
    assert "Prophet" in title and "LightGBM" not in title


def test_backtest_title_names_both_models_on_a_tie():
    fm = fold_metrics({**FOLDS, "lightgbm": [0.1, 0.1], "prophet": [0.1, 0.1]})
    title = report.backtest_title(fm)
    assert "tie" in title and "Prophet" in title and "LightGBM" in title


def test_backtest_title_is_neutral_when_winner_changes():
    fm = fold_metrics({**FOLDS, "lightgbm": [0.1, 0.3], "prophet": [0.2, 0.2]})
    assert "changes" in report.backtest_title(fm)


def test_stock_title_ignores_low_stock_that_misses_the_target():
    s = stock({**STOCK, "lightgbm": (1.1, 0.977), "prophet": (0.92, 0.985)}).set_index("model")
    title = report.stock_title(s)
    assert "Prophet" in title and "Seasonal" not in title and "LightGBM" not in title


def test_stock_title_when_no_model_meets_target():
    s = stock({m: (1.0, 0.80) for m in report.LABELS}).set_index("model")
    assert "No model meets" in report.stock_title(s)


def test_both_charts_are_written(tmp_path):
    (tmp_path / "figures").mkdir()
    r = {"fold_metrics": fold_metrics({**FOLDS, "lightgbm": [0.2, 0.2], "prophet": [0.1, 0.1]}),
         "stock": stock({**STOCK, "lightgbm": (1.1, 0.977), "prophet": (0.92, 0.985)})}
    report.fig_backtest(r, tmp_path)
    report.fig_stock(r, tmp_path)
    assert (tmp_path / "figures" / "backtest.png").exists()
    assert (tmp_path / "figures" / "safety_stock.png").exists()
