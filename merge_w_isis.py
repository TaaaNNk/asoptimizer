import os
import pandas as pd

pred_file = os.path.join(os.getcwd(), "screen_results.csv")
exp_file = "./dataset/HIF1A/experiments.csv"
smi_file = "./dataset/HIF1A/smiles.csv"
out_file = os.path.join(os.getcwd(), "screen_results_readable.csv")

pred = pd.read_csv(pred_file)
exp = pd.read_csv(exp_file, encoding="cp949")
smi = pd.read_csv(smi_file, encoding="cp949")

pred = pred.rename(columns={"ids": "ISIS", "gt": "Inhibition_from_tfrecord"})

out = pred.merge(exp, on="ISIS", how="left").merge(smi, on="ISIS", how="left")
out = out.sort_values("Preds", ascending=False).reset_index(drop=True)

preferred_cols = [
    "rank",
    "ISIS",
    "Sequence",
    "Modification",
    "Chemical_Pattern",
    "Linkage",
    "Linkage_Location",
    "Inhibition(%)",
    "Preds",
    "smiles",
]
out = out[[c for c in preferred_cols if c in out.columns]]

out.to_csv(out_file, index=False, encoding="utf-8-sig")
print(out.head(20).to_string(index=False))
print(f"\nSaved to: {out_file}")
