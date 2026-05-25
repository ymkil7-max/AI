"""
 2026.03.11 MachineLearningProgramming Assignment 03
 name   : Kil YoungMin
 desc   : 1. get tesla stock information in 2020 from internet
          2. preprocessing 3 ("duplicates handling")
                Intentionally generate duplicate data for testing  "duplicates handling"
            "remove Completely duplicate data"
         3. data split dropped_dup_data (6:2:2)
               Separate 20% of the total for "test_set"
               Separate 25% of the remaining 80% as a validation set (20% of the total effect)
               save 3 files
"""
#import sys
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from datetime import datetime

import yfinance as yf # conda install -c conda-forge yfinance
#from sklearn.preprocessing import StandardScaler, MinMaxScaler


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
    #return download_dir, data
    return download_dir, pd.concat([data, data], ignore_index=True) # Creation of duplicate data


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
    print("*" * 28, "duplicated_data_cnt", "*" * 28)
    print("duplicated_orig_cnt            : ", orig_data.shape)
    print("*" * 79)

    # 2.1: Drop completely duplicate data
    new_data = orig_data.copy()
    new_data = new_data.drop_duplicates() #  remove Completely duplicate data
    print("*" * 25, "Drop entire Column[Dividents]", "*" * 23)
    print("Drop completely duplicate data : ", new_data.shape)
    print("*" * 79)


    #sys.exit(0)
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
    # 3:4 save as file
    output_dir.mkdir(parents=True, exist_ok=True)  # create if not exist
    train_set.to_csv(output_dir / "TSLA_2020_train.csv", index=False)
    valid_set.to_csv(output_dir / "TSLA_2020_valid.csv", index=False)
    test_set.to_csv(output_dir / "TSLA_2020_test.csv", index=False)
    print(" Saving Files Completed")
    print("*" * 79)
    print(f"Files saved in : {output_dir}")
    print("*" * 79)

