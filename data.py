"""Read the CSV, build features and cut scaled train/validation/test windows."""

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import MinMaxScaler

import config

NUMBERS = ["Price", "Open", "High", "Low"]

def load(path):
    """Return the cleaned frame: dates ascending, numbers as floats, volume in millions."""
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    df = df.sort_values("Date", kind="mergesort").reset_index(drop=True)
    for name in NUMBERS:
        df[name] = df[name].str.strip().str.replace(",", "", regex=False).astype(float)
    df["Change %"] = df["Change %"].str.strip().str.removesuffix("%").astype(float)

    volume = df["Vol."].str.strip()
    volume = volume.where(volume != "")                  # blanks become NaN
    ending = volume.str[-1].str.upper()
    suffix = ending.isin(("K", "M", "B"))
    number = pd.to_numeric(volume.where(~suffix, volume.str[:-1]), errors="raise")
    factor = pd.Series(1.0, index=volume.index).mask(ending == "K", 1e-3).mask(ending == "B", 1e3)
    df["Vol."] = (number * factor).ffill()               # previous day only, never the future
    df["Medium"] = (df["High"] + df["Low"]) / 2
    return df

def matrix(df):
    """Feature matrix in config order, one row per trading day."""
    return np.column_stack([df[name].to_numpy(dtype=np.float64) for name in config.FEATURES])
