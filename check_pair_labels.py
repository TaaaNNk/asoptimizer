import pandas as pd
import numpy as np
from pathlib import Path

BASE = Path(".")
EXP_FILE = BASE / "dataset" / "experiments_with_smiles.csv"
TRAIN_FILE = BASE / "dataset" / "train_set_id.csv"
TEST_FILE = BASE / "dataset" / "test_set_id.csv"

ID_COL = "ISIS"
Y_COL = "Inhibition(%)"
SMILES_COL = "Smiles"


def load_data():
    exp = pd.read_csv(EXP_FILE)
    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)
    return exp, train, test


def summarize_experiment_duplicates(exp: pd.DataFrame):
    print("\n=== 1) experiments_with_smiles.csv 基本情况 ===")
    print(f"rows: {len(exp)}")
    print(f"unique ISIS: {exp[ID_COL].nunique()}")

    vc = exp[ID_COL].value_counts()
    dup_ids = vc[vc > 1]
    print(f"duplicated ISIS count: {len(dup_ids)}")
    if len(dup_ids) > 0:
        print("\n重复 ISIS 次数分布：")
        print(dup_ids.describe())

    y_nunique = exp.groupby(ID_COL)[Y_COL].nunique(dropna=False)
    multi_y = y_nunique[y_nunique > 1]
    print(f"\nISIS with >1 unique {Y_COL}: {len(multi_y)}")

    if SMILES_COL in exp.columns:
        s_nunique = exp.groupby(ID_COL)[SMILES_COL].nunique(dropna=False)
        multi_smiles = s_nunique[s_nunique > 1]
        print(f"ISIS with >1 unique {SMILES_COL}: {len(multi_smiles)}")
    else:
        multi_smiles = pd.Series(dtype=int)

    return dup_ids.index.tolist(), multi_y.index.tolist(), multi_smiles.index.tolist()


def build_unique_mapping(exp: pd.DataFrame):
    """
    构建 ISIS -> 单一 inhibition 的映射。
    如果一个 ISIS 对应多个不同 inhibition，就记为冲突，不纳入唯一映射。
    """
    grp = exp.groupby(ID_COL)[Y_COL].agg(lambda x: sorted(pd.unique(x.dropna())))
    ok = grp[grp.apply(len) == 1]
    bad = grp[grp.apply(len) != 1]

    mapping = ok.apply(lambda x: x[0]).to_dict()

    print("\n=== 2) ISIS -> inhibition 映射情况 ===")
    print(f"unique-mappable ISIS: {len(mapping)}")
    print(f"ambiguous ISIS (multiple/no inhibition values): {len(bad)}")

    return mapping, bad


def attach_inhibitions(pairs: pd.DataFrame, mapping: dict, name: str):
    df = pairs.copy()

    df["front_inhib"] = df["front_id"].map(mapping)
    df["back_inhib"] = df["back_id"].map(mapping)

    df["front_missing"] = df["front_inhib"].isna()
    df["back_missing"] = df["back_inhib"].isna()
    df["any_missing"] = df["front_missing"] | df["back_missing"]

    usable = df[~df["any_missing"]].copy()

    usable["diff_front_minus_back"] = usable["front_inhib"] - usable["back_inhib"]
    usable["abs_diff"] = usable["diff_front_minus_back"].abs()

    usable["front_gt_back"] = usable["front_inhib"] > usable["back_inhib"]
    usable["front_lt_back"] = usable["front_inhib"] < usable["back_inhib"]
    usable["front_eq_back"] = usable["front_inhib"] == usable["back_inhib"]

    print(f"\n=== 3) {name} pair 可映射情况 ===")
    print(f"total pairs: {len(df)}")
    print(f"usable pairs: {len(usable)}")
    print(f"missing pairs: {len(df) - len(usable)}")

    return df, usable


def evaluate_label_hypotheses(usable: pd.DataFrame, name: str):
    """
    检查几种可能：
    H1: label=1 <=> front > back
    H2: label=1 <=> front < back
    H3: 仅看 label=1 时，front-back 的分布
    H4: 是否大多数满足 |diff| > 10
    """
    print(f"\n=== 4) {name} label 关系验证 ===")

    labels = sorted(usable["labels"].dropna().unique().tolist())
    print(f"labels present: {labels}")

    if set(labels) <= {0, 1}:
        acc_h1 = (usable["labels"] == usable["front_gt_back"].astype(int)).mean()
        acc_h2 = (usable["labels"] == usable["front_lt_back"].astype(int)).mean()

        print(f"H1: label=1 表示 front_inhib > back_inhib   -> agreement = {acc_h1:.4f}")
        print(f"H2: label=1 表示 front_inhib < back_inhib   -> agreement = {acc_h2:.4f}")

    print("\n按 label 分组的 inhibition 差值统计：")
    grp = usable.groupby("labels")["diff_front_minus_back"].describe()
    print(grp)

    print("\n按 label 分组的 abs(diff) 统计：")
    grp_abs = usable.groupby("labels")["abs_diff"].describe()
    print(grp_abs)

    print("\n满足 |front-back| > 10 的比例：")
    gt10 = usable.groupby("labels")["abs_diff"].apply(lambda x: (x > 10).mean())
    print(gt10)

    print("\nfront == back 的 pair 数：", int(usable["front_eq_back"].sum()))

    print("\n随机抽样 20 条：")
    sample_cols = [
        "front_id", "back_id", "labels",
        "front_inhib", "back_inhib",
        "diff_front_minus_back", "abs_diff"
    ]
    print(usable[sample_cols].sample(min(20, len(usable)), random_state=1).to_string(index=False))


def inspect_conflicting_ids(exp: pd.DataFrame, id_list, title: str, max_ids: int = 10):
    if not id_list:
        print(f"\n=== {title}: none ===")
        return

    print(f"\n=== {title}: showing up to {max_ids} ISIS ===")
    show_ids = id_list[:max_ids]
    cols = [c for c in [ID_COL, Y_COL, "Sequence", "Modification", "Chemical_Pattern", "Cell_line", "ASO_volume(nM)", "Treatment_Period(hours)", SMILES_COL] if c in exp.columns]

    sub = exp[exp[ID_COL].isin(show_ids)][cols].sort_values(ID_COL)
    print(sub.to_string(index=False))


def main():
    exp, train, test = load_data()

    dup_ids, multi_y_ids, multi_smiles_ids = summarize_experiment_duplicates(exp)
    mapping, bad = build_unique_mapping(exp)

    inspect_conflicting_ids(exp, multi_y_ids, "ISIS with multiple inhibition values")
    inspect_conflicting_ids(exp, multi_smiles_ids, "ISIS with multiple smiles values")

    _, train_usable = attach_inhibitions(train, mapping, "train")
    _, test_usable = attach_inhibitions(test, mapping, "test")

    evaluate_label_hypotheses(train_usable, "train")
    evaluate_label_hypotheses(test_usable, "test")

    # 额外输出一个可复查文件
    out_train = train_usable.copy()
    out_test = test_usable.copy()
    out_train.to_csv("train_pairs_with_inhibition_check.csv", index=False)
    out_test.to_csv("test_pairs_with_inhibition_check.csv", index=False)
    print("\nSaved:")
    print("  train_pairs_with_inhibition_check.csv")
    print("  test_pairs_with_inhibition_check.csv")


if __name__ == "__main__":
    main()
