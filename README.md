# Shapley values from scratch

**Question:** Can sampled Shapley values be written in a few lines, and do they add up?

## Result

![result](figure.png)

| feature | value | shapley |
|---|---|---|
| s5 | -0.0578 | -31.35 |
| bmi | -0.0407 | -17.8964 |
| sex | 0.0507 | -4.3685 |
| bp | -0.0332 | -4.1142 |
| s2 | -0.0696 | 3.7747 |
| age | -0.0854 | 2.859 |
| s4 | -0.0395 | -2.1804 |
| s1 | -0.0814 | 1.5415 |
| s6 | -0.0425 | -1.3164 |
| s3 | -0.0066 | 0.8652 |

For this patient, s5 (-31) and bmi (-18) pull the prediction down far more than anything else.

## Run it

```bash
pip install -r requirements.txt
python -m unittest -v
python experiment.py
```

`notebook.ipynb` is the same thing as a self-contained Kaggle notebook. No downloads needed.

## Keep in mind

Sampling gives estimates. Absent features are drawn from the training data, which ignores how features move together.

This is a small teaching study. The numbers describe this setup only, and an explanation of a
model is not evidence that a feature causes anything.
