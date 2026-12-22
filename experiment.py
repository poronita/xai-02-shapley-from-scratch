"""Monte Carlo Shapley values, no shap library.

For each random feature order we switch features from a background row to the
row being explained, one at a time, and credit each feature with the change.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

SEED = 7


def shapley(predict, row, background, n_orders=200, seed=SEED):
    rng = np.random.default_rng(seed)
    d = len(row)
    phi = np.zeros(d)
    base = 0.0
    for _ in range(n_orders):
        start = background[rng.integers(len(background))]
        order = rng.permutation(d)
        # d+1 rows: nothing switched, then one more feature each step
        steps = np.tile(start, (d + 1, 1))
        for i, j in enumerate(order, 1):
            steps[i:, j] = row[j]
        out = predict(steps)
        phi[order] += np.diff(out)
        base += out[0]
    return phi / n_orders, base / n_orders


def fit():
    X, y = load_diabetes(return_X_y=True, as_frame=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=SEED)
    model = RandomForestRegressor(200, min_samples_leaf=5, random_state=SEED).fit(Xtr.values, ytr)
    return model, Xtr, Xte


def run():
    model, Xtr, Xte = fit()
    row = Xte.iloc[0].values
    phi, base = shapley(model.predict, row, Xtr.values)
    table = pd.DataFrame({"feature": Xtr.columns, "value": row, "shapley": phi})
    table = table.sort_values("shapley", key=abs, ascending=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(table.feature, table.shapley, color=np.where(table.shapley > 0, "#d9531e", "#1f5fa8"))
    ax.invert_yaxis()
    ax.set_title(f"Why this prediction is {model.predict([row])[0]:.0f}, not {base:.0f}")
    return table, fig


if __name__ == "__main__":
    from report import save

    save(*run())
