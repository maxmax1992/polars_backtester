#!/usr/bin/env python3
"""
Unit tests for Pine Script indicator implementations.
Validates that indicators match expected behavior.
"""

import numpy as np
from pinescript_indicators import ta


def test_sma():
    """Test Simple Moving Average"""
    print("Testing SMA...")

    # Test data
    data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])

    # SMA period 3
    sma = ta.sma(data, 3)

    # Expected: [1, 1.5, 2, 3, 4, 5, 6, 7, 8, 9]
    assert np.isclose(sma[2], 2.0), f"SMA[2] should be 2.0, got {sma[2]}"
    assert np.isclose(sma[5], 5.0), f"SMA[5] should be 5.0, got {sma[5]}"

    print("  ✅ SMA test passed")


def test_atr():
    """Test Average True Range"""
    print("Testing ATR...")

    # Simple test data
    high = np.array([10, 12, 11, 13, 15, 14, 16])
    low = np.array([8, 9, 9, 11, 12, 12, 14])
    close = np.array([9, 11, 10, 12, 14, 13, 15])

    atr = ta.atr(high, low, close, period=3)

    # ATR should be positive
    assert np.all(atr >= 0), "ATR should be non-negative"
    # ATR should increase with volatility
    assert atr[-1] > 0, "ATR should be positive"

    print(f"  ATR values (last 5): {atr[-5:]}")
    print("  ✅ ATR test passed")


def test_supertrend():
    """Test Supertrend indicator"""
    print("Testing Supertrend...")

    # Generate simple uptrend data
    n = 50
    close = np.linspace(100, 150, n)  # Simple uptrend
    high = close + 2
    low = close - 2

    st, direction = ta.supertrend(high, low, close, factor=2.0, atr_period=10)

    # In a strong uptrend, direction should eventually be -1 (bullish)
    assert direction[-1] == -1, f"In uptrend, direction should be -1, got {direction[-1]}"

    # Supertrend should be below price in uptrend
    assert st[-1] < close[-1], "In uptrend, supertrend should be below price"

    print(f"  Final direction: {direction[-1]} (should be -1 for uptrend)")
    print(f"  Final ST: {st[-1]:.2f}, Final close: {close[-1]:.2f}")
    print("  ✅ Supertrend test passed")


def test_dmi_adx():
    """Test DMI/ADX indicator"""
    print("Testing DMI/ADX...")

    # Generate trending data
    n = 100
    close = np.linspace(100, 150, n)
    high = close + np.random.rand(n) * 2
    low = close - np.random.rand(n) * 2

    di_plus, di_minus, adx = ta.dmi(high, low, close, period=14)

    # In uptrend, DI+ should generally be higher than DI-
    assert di_plus[-1] > di_minus[-1], "In uptrend, DI+ should be > DI-"

    # ADX should be positive
    assert np.all(adx >= 0), "ADX should be non-negative"

    # ADX should be reasonable in a trending market
    assert adx[-1] > 10, "ADX should be reasonably high during trending market"

    print(f"  Final DI+: {di_plus[-1]:.2f}")
    print(f"  Final DI-: {di_minus[-1]:.2f}")
    print(f"  Final ADX: {adx[-1]:.2f}")
    print("  ✅ DMI/ADX test passed")


def main():
    print("="*70)
    print("🧪 INDICATOR UNIT TESTS")
    print("="*70)
    print()

    test_sma()
    test_atr()
    test_supertrend()
    test_dmi_adx()

    print()
    print("="*70)
    print("✅ All tests passed!")
    print("="*70)


if __name__ == "__main__":
    main()
