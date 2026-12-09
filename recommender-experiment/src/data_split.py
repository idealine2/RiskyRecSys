from typing import Tuple
import pandas as pd
import argparse
from pathlib import Path

# save resulting as dict [ "user": { "train": list, "val": list, "test": list } ]

T = 3 # minimum no. training interactions excl validation
V = 1 # no. validation interactions per user
K = 5 # no. test interactions per user
MIN_INT = T + K + 1 # minimum no. interactions for test users

MAX_SEQ_LEN = 50  # must equal MAX_ITEM_LIST_LENGTH in the config
SEQ_COLS = ["user:token", "item_id:token", "item_id_list:token_seq", "timestamp:float"]

def get_args():
    arg = argparse.ArgumentParser()
    arg.add_argument('data_dir', type=str)
    return arg.parse_args()

def split_row(ds: pd.DataFrame, k: int, v: int, min_train: int) -> pd.DataFrame:
    """
    Split row, assumes len(items) > min_train + k + v
    :param ds: dataset dataframe
    :param k: no. test interactions per user
    :param v: no. validation users
    :param min_train: minimum no. train interactions per user
    :return: dataframe with splits as columns
    """
    df: pd.DataFrame = ds.copy()
    min_int = min_train + k + v + 1
    train = []
    test = []
    val = []
    for _, row in df.iterrows():
        if len(row["items"]) >= min_int:
            test.append(row["items"][-k:])
            val.append(row["items"][-(k+v):-k])
            train.append(row["items"][:-(k+v)])
        else:
            test.append([])
            val.append(row["items"][-v:])
            train.append(row["items"][:-v])
    df["test"] = test
    df["val"] = val
    df["train"] = train
    return df

def main():
    args = get_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists(): raise FileNotFoundError(f"Data dir does not exist: {ds}")
    ds = data_dir / "MicroLens-100k_pairs.tsv"
    if not ds.exists(): raise FileNotFoundError(f"Cannot find .tsv file: {ds}")

    DS_NAME = "microlens-100k"
    BENCHMARK_DIR = data_dir / DS_NAME
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    SUFFIX = {"train": "train", "val": "valid", "test": "test"}

    outputs = {
        "full": data_dir / 'MicroLens-100k_pairs_split.tsv',
        "train": data_dir / 'train_split.txt',
        "test": data_dir / 'test_split.txt',
        "val": data_dir / 'val_split.txt',
    }

    full_ds = pd.read_csv(ds, sep='\t', header=None).rename(columns={0: 'user', 1: 'item_list'})
    full_ds["items"] = full_ds["item_list"].str.split(" ")
    # sampled = data_split(full_ds, 5, 3, 1)
    df: pd.DataFrame = full_ds.copy()
    df = split_row(df, K, V, T)

    print("="*100)
    print("\t\t Statistics")
    print("="*100)
    print("No. of users:", len(df))
    print("No. of test users: ", len(df[df["test"].apply(len) > 0]))
    print("Average training sequence length: ", df["train"].apply(lambda x: len(x)).mean())
    print("="*100)
    df.to_csv(outputs["full"], sep='\t', index=False)

    # Save as RecBole benchmark files: {dataset}.train.inter / .valid.inter / .test.inter
    # (used via `benchmark_filename: [train, valid, test]` in configs/microlens.yaml).
    # Timestamps are the real ones from the full interaction file, looked up by (user, item).
    csv_path = data_dir / "MicroLens-100k_pairs.csv"
    csv = pd.read_csv(csv_path)
    csv = csv.rename(columns={ "user": "user:token", "item": "item:token", "timestamp": "timestamp:float" })
    csv.to_csv(BENCHMARK_DIR / f"{DS_NAME}.inter", sep="\t", index=False)


    inter = pd.read_csv(f"{BENCHMARK_DIR}/{DS_NAME}.inter", sep="\t")
    assert not inter.duplicated(["user:token", "item:token"]).any()  # (user, item) must identify a timestamp

    for s, suffix in SUFFIX.items():
        out = df[["user", s]].explode(s).dropna()
        out.columns = ["user:token", "item:token"]  # names of the source .inter file
        out = out.astype({"user:token": int, "item:token": int})
        out = out.merge(inter, on=["user:token", "item:token"], how="left", validate="many_to_one")
        assert out["timestamp:float"].notna().all(), f"{s}: interactions missing a timestamp"
        out = out.rename(columns={"item:token": "item_id:token"})  # RecBole field is item_id
        out.to_csv(f"{BENCHMARK_DIR}/{DS_NAME}.{suffix}.inter", sep="\t", index=False)
        print(s, len(out))

    # Sequential splits
    ts = dict(zip(zip(inter["user:token"], inter["item:token"]), inter["timestamp:float"]))
    seq_rows = {s: [] for s in SUFFIX}
    for user, train, val, test in df[["user", "train", "val", "test"]].itertuples(index=False):
        user, hist = int(user), []
        for s, items in (("train", train), ("val", val), ("test", test)):
            for item in map(int, items):
                if hist:
                    seq_rows[s].append((user, item, " ".join(map(str, hist[-MAX_SEQ_LEN:])), ts[(user, item)]))
                hist.append(item)

    for s, suffix in SUFFIX.items():
        out = pd.DataFrame(seq_rows[s], columns=SEQ_COLS)
        out.to_csv(f"{BENCHMARK_DIR}/{DS_NAME}.{suffix}_seq.inter", sep="\t", index=False)
        print(s, len(out))

if __name__ == "__main__":
    main()