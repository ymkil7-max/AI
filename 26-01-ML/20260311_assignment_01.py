"""
 2026.03.11 MachineLearningProgramming Assignment 01
 name   : Kil YoungMin
 desc   : 1. get tesla stock information in 2020 from internet
          2. preprocessing 1 ("missing data processing")
               "Drop rows" that [Stock Splits] is great than zero
               "Drop Column" [Dividends] because All rows have values of zero
               "Impute with median"
                  Change the top 20% and bottom 20% of Value to the median
         3. data split (6:2:2)
               Separate 20% of the total for "test_set"
               Separate 25% of the remaining 80% as a validation set (20% of the total effect)
               save 3 files
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from datetime import datetime

import yfinance as yf # conda install -c conda-forge yfinance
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
    output_dir.mkdir(parents=True, exist_ok=True)  # create if not exist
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

    # 2: option 1 Drop rows that "Stock Splits" is great than zero
    new_data = orig_data.copy()
    new_data = new_data[new_data["Stock Splits"] ==0]
    print("*" * 15, "Drop rows that [Stock Splits] is great than zero ", "*" * 13)
    print("new_data            : ", new_data.shape)
    print("*" * 79)

    # 2: option 2 Drop entire Column[Dividends], because All rows have values of zero
    new_data = new_data.drop("Dividends", axis=1)
    print("*" * 25, "Drop entire Column[Dividents]", "*" * 23)
    print("new_data           : ", new_data.shape)
    print("*" * 79)
    # 2: option 3 Change the top 20% and bottom 20% of x to the Median
    low = new_data["Volume"].quantile(0.2)
    high = new_data["Volume"].quantile(0.8)
    mean = new_data["Volume"].mean()
    med = new_data["Volume"].median()
    new_data.loc[new_data["Volume"] <= low, "Volume"] = med
    new_data.loc[new_data["Volume"] >= high, "Volume"] = med
    print("*" * 13, "Change the top 20% and bottom 20% of x to the Median", "*" * 12)
    print("new_data           : ", new_data.shape)
    print("[volume].mean      : ", mean, " -> " , new_data["Volume"].mean())
    print("*" * 79)
    # 3: data split (6:2:2)
    # 3:1 Separate 20% of the total for "test_set"
    train_valid_set, test_set = train_test_split(
        new_data, test_size=0.2, random_state=42
    )
    # 3:2 Separate 25% of the remaining 80% as a validation set
    #     (20% of the total effect)
    train_set, valid_set = train_test_split(
        train_valid_set, test_size=0.25, random_state=42
    )
    # 3:3 Split result output
    print("*" * 29, "Split result output", "*" * 28)
    print(f"Total dataset           : {len(new_data)} rows")
    print(f"Train dataset(60%)      : {len(train_set)} rows")
    print(f"Validation dataset(20%) : {len(valid_set)} rows")
    print(f"Test dataset(20%)       : {len(test_set)} rows")
    print("*" * 79)
    # 3:4 save as file
    train_set.to_csv(output_dir / "TSLA_2020_train.csv", index=False)
    valid_set.to_csv(output_dir / "TSLA_2020_valid.csv", index=False)
    test_set.to_csv(output_dir / "TSLA_2020_test.csv", index=False)
    print(" Saving Files Completed")
    print("*" * 79)
    print(f"Files saved in : {output_dir}")
    print("*" * 79)

