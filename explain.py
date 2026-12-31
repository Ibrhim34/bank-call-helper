import pandas as pd, shap

def contributions(model, row):
    """How much each input moved this prediction away from the average (SHAP)."""
    ready = model[:-1].transform(row)
    values = shap.TreeExplainer(model[-1]).shap_values(ready)
    values = values[1][0] if isinstance(values, list) else values[0, :, 1]
    total = {}
    for name, v in zip(model.named_steps["pre"].get_feature_names_out(), values):
        name = name.split("__", 1)[1]
        # join the one-hot columns back to the original input
        col = next((c for c in row.columns if name == c or name.startswith(c + "_")), name)
        if col in ("contacted_before", "pdays"):
            col = "time since last contact"
        total[col] = total.get(col, 0) + v
    return pd.Series(total)
