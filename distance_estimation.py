import numpy as np
import pandas as pd


def estimate_ble_distance(
    df: pd.DataFrame, n: float, txpower: float, window_size: int = 5
) -> np.ndarray:
    """
    Estimate BLE distance from RSSI values using moving average smoothing.

    Parameters:
        df (pd.DataFrame): BLE data containing 'rssi' column.
        n (float): Path loss exponent.
        txpower (float): RSSI at 1 meter.
        window_size (int): Window size for moving average.

    Returns:
        pd.DataFrame: Original df with added 'rssi_smoothed' and 'estimated_distance' columns.
    """
    df = df.copy()
    df["rssi_smoothed"] = df["rssi"].rolling(window=window_size, min_periods=1).mean()
    df["estimated_distance"] = 10 ** ((txpower - df["rssi_smoothed"]) / (10 * n))
    return df
