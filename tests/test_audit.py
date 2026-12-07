import numpy as np
import pandas as pd

from traintriage.audit import audit
from traintriage.report import render_html


def demo():
    n = 80
    y = np.tile([0, 1], n // 2)
    return pd.DataFrame({"entity": np.arange(n) // 2, "when": pd.date_range("2025-01-01", periods=n), "available": pd.date_range("2025-01-02", periods=n), "signal": np.arange(n) % 7, "copy": y, "target": y})


def test_confirmed_leaks_and_evaluation():
    result = audit(demo(), "target", group="entity", time="when", available_at={"copy": "available"})
    assert "FUTURE_FEATURE" in {f["code"] for f in result["findings"]}
    assert result["evaluation"]["status"] == "ok"
    assert "copy" in result["evaluation"]["removed_features"]


def test_target_copy_and_html_escape():
    frame = demo().rename(columns={"copy": "<script>"})
    result = audit(frame, "target", evaluate=False)
    assert "TARGET_COPY" in {f["code"] for f in result["findings"]}
    assert "&lt;script&gt;" in render_html(result)


def test_reject_nonbinary():
    frame = demo()
    frame["target"] = np.arange(len(frame))
    try:
        audit(frame, "target")
    except ValueError as exc:
        assert "binary" in str(exc)
    else:
        raise AssertionError("expected ValueError")
