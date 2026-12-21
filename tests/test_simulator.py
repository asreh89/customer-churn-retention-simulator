"""Unit tests for the customer retention simulator."""

import pytest

from src.simulator import simulate_campaign


def test_campaign_calculations():
    """Verify campaign financial calculations."""

    results = simulate_campaign(
        probabilities=[0.8, 0.6, 0.2],
        threshold=0.5,
        campaign_cost=30,
        retention_success_rate=0.25,
        retained_customer_value=400
    )

    assert results["Total Customers"] == 3
    assert results["Targeted Customers"] == 2

    assert results["Expected Churners Targeted"] == pytest.approx(1.4)
    assert results["Expected Customers Retained"] == pytest.approx(0.35)

    assert results["Campaign Cost"] == pytest.approx(60)
    assert results["Contribution Preserved"] == pytest.approx(140)
    assert results["Net Contribution"] == pytest.approx(80)
    assert results["ROI (%)"] == pytest.approx(133.333333)


def test_no_targeted_customers():
    """Verify behavior when no customers are targeted."""

    results = simulate_campaign(
        [0.1, 0.2, 0.3],
        0.5,
        30,
        0.25,
        400
    )

    assert results["Targeted Customers"] == 0
    assert results["Campaign Cost"] == 0
    assert results["Net Contribution"] == 0
    assert results["ROI (%)"] is None


def test_threshold_boundary():
    """Customers equal to the threshold are targeted."""

    results = simulate_campaign(
        [0.36, 0.37, 0.38],
        0.37,
        30,
        0.25,
        400
    )

    assert results["Targeted Customers"] == 2


def test_invalid_probabilities():
    """Reject probabilities outside the valid range."""

    with pytest.raises(ValueError):
        simulate_campaign(
            [0.5, 1.2],
            0.5,
            30,
            0.25,
            400
        )


def test_invalid_retention_rate():
    """Reject invalid retention success rates."""

    with pytest.raises(ValueError):
        simulate_campaign(
            [0.8, 0.6],
            0.5,
            30,
            1.5,
            400
        )