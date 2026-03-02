"""
Process CPM data to calculate the half-life of an isotope. Originally
designed to work alongside a 75SeHCAT test, therefore expecting a result
around 119.78 days
"""

from datetime import datetime
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COL_TIMESTAMP = "Timestamp"
COL_TIME_SINCE = "Time since dose"
COL_TIME_SINCE_AS_HOURS = "Time since dose (hours)"
COL_COUNTS_15M = "Counts in 15m"
COL_COUNTS_PER_MIN = "CPM average"
DATA_FOLDER = "data"
DOSAGE_POINT = "2026-03-02T11:45:00Z"
FILENAME_DATETIME_FORMAT = "geiger-%Y-%m-%d--%H-%M-%S.csv"
OUTPUT_FOLDER = "output"

def import_and_validate_data(file_name):
    """
    Imports raw CSV data and performs basic validation on the data's integrity.

    Assumes:
    · Contigous data

    Performs the following checks:
    · Validates at least 900 data points

    Returns a single array of exactly 900 data points.
    """
    raw_data = np.genfromtxt(file_name, delimiter=",", skip_header=1)

    if len(raw_data) < 900:
        raise RuntimeError(f"File {file_name} doesn't contain at least 900 records")

    data = raw_data[0:900,1]
    return data

def calculate_cpm_mean(array):
    """
    Calculate the mean CPM from a 15 minute reading.
    """
    cpms = []
    for minute in range(15):
        start = minute * 60
        end = start + 60
        cpms.append(np.sum(array[start:end]))
    return np.mean(cpms)

def load_data():
    """
    Load the data
    """
    data = {
        COL_TIMESTAMP: [],
        COL_TIME_SINCE: [],
        COL_COUNTS_15M: [],
        COL_COUNTS_PER_MIN: [],
    }
    dose_timestamp = datetime.strptime(DOSAGE_POINT, "%Y-%m-%dT%H:%M:%SZ")
    # Scan files in data folder
    for file in os.listdir(DATA_FOLDER):
        filename = os.fsdecode(file)
        if filename.startswith("geiger-") and filename.endswith(".csv"):
            timestamp = datetime.strptime(filename, FILENAME_DATETIME_FORMAT)
            file_data = import_and_validate_data(f"{DATA_FOLDER}/{filename}")
            cpm_mean = calculate_cpm_mean(file_data)
            data[COL_TIMESTAMP].append(timestamp)
            data[COL_TIME_SINCE].append(timestamp - dose_timestamp)
            data[COL_COUNTS_15M].append(np.sum(file_data))
            data[COL_COUNTS_PER_MIN].append(cpm_mean)
            print(f"Mean CPM {timestamp}: {cpm_mean:.0f}")

    df = pd.DataFrame(data)
    df[COL_TIME_SINCE_AS_HOURS] = df[COL_TIME_SINCE].dt.total_seconds() / 60 / 60
    return df

def estimate_half_life(df):
    """
    Estimate the radioactive half-life from the exponential fit.
    Returns half-life in days.
    """
    # Fit log(count) = a * t + b  (t in hours)
    slope, _ = np.polyfit(
        df[COL_TIME_SINCE_AS_HOURS],
        np.log(df[COL_COUNTS_15M]),
        1,
    )
    # decay constant λ = -slope (per hour)
    decay_constant_per_hour = -slope
    half_life_hours = np.log(2) / decay_constant_per_hour
    return half_life_hours / 24  # convert to days

def main():
    """Program startpoint"""

    # Find background file
    background = import_and_validate_data(f"{DATA_FOLDER}/background.csv")
    background_mean_cpm = calculate_cpm_mean(background)
    print(f"Mean background CPM: {background_mean_cpm:.0f}")

    # Load data
    df = load_data()

    # Prepare output folder
    linear_path = f"{OUTPUT_FOLDER}/linear.png"
    log_path = f"{OUTPUT_FOLDER}/logarithmic.png"
    try:
        os.remove(linear_path)
    except FileNotFoundError:
        pass
    try:
        os.remove(log_path)
    except FileNotFoundError:
        pass
    os.rmdir(OUTPUT_FOLDER)
    os.makedirs(OUTPUT_FOLDER)

    # Produce linear graph of 15m counts against time since dose.
    plt.figure(figsize=(10, 6))
    plt.scatter(df[COL_TIME_SINCE_AS_HOURS], df[COL_COUNTS_15M], color="blue", label="Counts/15m")
    plt.axhline(
        y=background_mean_cpm * 15,
        color="red",
        linestyle="--",
        label="Background counts/15m"
    )
    plt.xlim(left=0)
    plt.ylim(bottom=0)
    plt.title("Radioactivity since 75Se dosage")
    plt.xlabel("Time since dosage (hours)")
    plt.ylabel("Counts/15m")
    plt.legend()
    plt.grid()
    plt.savefig(linear_path)

    # Produce logarithmic graph.
    plt.yscale("log")

    # Calculate linear regression on log graph
    slope, intercept = np.polyfit(df[COL_TIME_SINCE_AS_HOURS], np.log(df[COL_COUNTS_15M]), 1)
    linear_regression = slope * df[COL_TIME_SINCE_AS_HOURS] + intercept
    plt.plot(df[COL_TIME_SINCE_AS_HOURS], linear_regression, color="green", label="Regression")
    plt.savefig(log_path)

    # Calculate half life estimate
    half_life_days = estimate_half_life(df)
    print(f"Estimated t½: {half_life_days:.2f} days")

if __name__ == "__main__":
    main()
