"""
 2026.03.11 MachineLearningProgramming Assignment 02
 name   : Kil YoungMin
 desc   : 1. get tesla stock information in 2020 from internet
          2. preprocessing 2 ("scaling & normalization")
                Before Scaling &Normalization,
                    Drop entire Column[Dividends], because All rows have values of zero
                "Scaling &Normalization"
                Numpy array to DataFrame
                compare first row values (orig_date VS scaling_data VS normalization_data)
         3. data split normalization_data (6:2:2)
               Separate 20% of the total for "test_set"
               Separate 25% of the remaining 80% as a validation set (20% of the total effect)
               save 3 files
"""
import sys
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from datetime import datetime

import yfinance as yf # conda install -c conda-forge yfinance
from sklearn.preprocessing import StandardScaler, MinMaxScaler


# pip install --upgrade yfinance // to solve "rate-limite" issue
#import requests      # for using cache session

def load_stock_data() :
    base_dir = Path(__file__).resolve().parent       # from source file path
    download_dir = base_dir / "Downloads"
    download_dir.mkdir(parents=True, exist_ok=True)  # create if not exist
    output_path = download_dir / "TSLA_2020.csv"
    #print(output_path)
    if output_path.exists():
        data = pd.read_csv(output_path, index_col=0, parse_dates=True)
        print(f"Loaded from: {output_path}")
    else:
        """
        session = requests.Session()
        data = yf.download(
            "TSLA",
            start="2020-01-01",
            end="2020-12-31",
            session=session,
        )
        """
        # use history for solving "rate-limite" issue
        tsla = yf.Ticker("TSLA")
        data = tsla.history(
            start="2020-01-01",
            end="2020-12-31",
        )
        data.to_csv(output_path)
        print(f"Saved to: {output_path}")
    return download_dir, data
    #return pd.concat([data, data], ignore_index=True) # Creation of duplicate data


if __name__ == "__main__":
    # 1. Load orig Data
    output_dir, orig_data = load_stock_data()
    output_dir = output_dir / datetime.now().strftime("%Y%m%d%H%M%S")

    #print(output_dir)
    #print("*" * 30 , "orig data", "*" * 30)
    #Date	Open	High	Low	Close	Volume	Dividends	Stock Splits
    # print(orig_data.head())
    # print(orig_data.tail())
    # print(orig_data.info())
    # print(orig_data.describe())
    # print(orig_data.isnull().sum())
    print("*" * 34, "orig data", "*" * 34)
    print("orig_cnt            : ", orig_data.shape)
    orig_median = orig_data["Volume"].median()
    print("orig[volume].median : ", orig_median)
    print("*" * 79)

    # 2.1: Before Scaling &Normalization,
    #      Drop entire Column[Dividends], because All rows have values of zero
    new_data = orig_data.copy()
    new_data = new_data.drop("Dividends", axis=1)
    print("*" * 25, "Drop entire Column[Dividents]", "*" * 23)
    print("new_data           : ", new_data.shape)
    print("*" * 79)
    # 2.2: Scaling &Normalization
    std_scaler = StandardScaler()
    min_max_scaler = MinMaxScaler()
    # 2.3: fit_transform returns a Numpy array
    result_std      = std_scaler.fit_transform(new_data)
    result_minmax   = min_max_scaler.fit_transform(new_data)
    print("*" * 20, "shape of Scaling & normalization Data", "*" * 20)
    print("result_std:          ", result_std.shape)
    print("result_minmax :      ", result_minmax.shape)
    # 2.4: Numpy array to DataFrame
    std_df = pd.DataFrame(result_std, columns=new_data.columns, index=new_data.index)
    minmax_df = pd.DataFrame(result_minmax, columns=new_data.columns, index=new_data.index)
    output_dir.mkdir(parents=True, exist_ok=True)  # create if not exist
    std_df.to_csv(output_dir / "TSLA_2020_std_orig.csv", index=False)
    minmax_df.to_csv(output_dir / "TSLA_2020_minmax_orig.csv", index=False)
    print("*" * 25, "compare first row values", "*" * 25)
    # header
    print(f"{'Column':<15} {'org_data':>15} {'result_std':>15} {'result_minmax':>15}")
    print("-" * 65)
    for i, col in enumerate(new_data.columns):
        new_val = new_data.iloc[0, i]
        # Volume column outputs with thousands separators
        if col == "Volume":
            new_val_str = f"{int(new_val):,}"
        else:
            new_val_str = f"{new_val:.6f}"

        print(f"{col:<15} {new_val_str:>15} {result_std[0, i]:>15.6f} {result_minmax[0, i]:>15.6f}")
    print("*" * 79)
    #sys.exit(0)
    # 3: data split (6:2:2)
    # 3:1 Separate 20% of the total for "test_set"
    train_valid_set, test_set = train_test_split(
        minmax_df, test_size=0.2, random_state=42
    )
    # 3:2 Separate 25% of the remaining 80% as a validation set
    #     (20% of the total effect)
    train_set, valid_set = train_test_split(
        train_valid_set, test_size=0.25, random_state=42
    )
    # 3:3 Split result output
    print("*" * 29, "Split result output", "*" * 28)
    print(f"Total MinMaxScalerOrig  : {len(minmax_df)} rows")
    print(f"Train dataset(60%)      : {len(train_set)} rows")
    print(f"Validation dataset(20%) : {len(valid_set)} rows")
    print(f"Test dataset(20%)       : {len(test_set)} rows")
    print("*" * 79)
    # 3:4 save as file
    #output_dir.mkdir(parents=True, exist_ok=True)  # create if not exist
    train_set.to_csv(output_dir / "TSLA_2020_train.csv", index=False)
    valid_set.to_csv(output_dir / "TSLA_2020_valid.csv", index=False)
    test_set.to_csv(output_dir / "TSLA_2020_test.csv", index=False)
    print(" Saving Files Completed")
    print("*" * 79)
    print(f"Files saved in : {output_dir}")
    print("*" * 79)

