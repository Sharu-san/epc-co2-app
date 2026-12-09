# Home CO₂ Predictor (app.py)

A small web app built on our final model. You describe a home, and it shows the predicted CO₂ per year and how much each retrofit upgrade would save.

It uses the Gradient Boosting model trained in `LDS7003M_EPC_CO2_Regression.ipynb` on 2025 EPC certificates for England (test R² 0.91, MAE 0.33 t/yr).

**Live app:** [add your streamlit.app link here]

The app is hosted on Streamlit Community Cloud. If nobody has used it for a while it goes to sleep, so you may need to click the button to wake it up (takes about 30 seconds).

---

## What you need

These files in the same folder:

```
epc-co2-app/
├── app.py
├── epc_model.joblib      ← saved by the last cell of the notebook
├── requirements.txt
└── README.md
```

`epc_model.joblib` is created by this cell at the end of the notebook:

```python
joblib.dump({'model': final, 'columns': list(X_train.columns), 'defaults': X_train.median()},
            'epc_model.joblib')
```

If the file isn't there, run the notebook first (or at least up to that cell).

**Python packages** (listed in `requirements.txt`):

```
joblib==1.6.0
numpy==2.5.5
pandas==3.1.2
scikit-learn==1.9.1
streamlit==1.68.0
```

The versions are pinned on purpose. The model was saved with scikit-learn 1.9.1, and a different version may not load it. Altair, used for the chart, comes with Streamlit.

---

## How to run it

1. Open a terminal in the project folder and activate the virtual environment:
   ```bash
   source .venv/bin/activate
   ```
2. Install the packages (first time only):
   ```bash
   pip install -r requirements.txt
   ```
3. Start the app:
   ```bash
   streamlit run app.py
   ```
4. It opens in your browser at `http://localhost:8501`. If it asks for an email the first time, just press Enter.
5. To stop it, click in the terminal and press `Ctrl + C`.

---

## Deploying it online

We deployed it on Streamlit Community Cloud (free):

1. Put `app.py`, `epc_model.joblib`, `requirements.txt` and this README in a public GitHub repository. The large CSV files are not needed.
2. Sign in at share.streamlit.io with GitHub and choose **Create app**.
3. Pick the repository, branch `main` and main file `app.py`.
4. Under **Advanced settings**, choose the same Python version used to train the model.
5. Click **Deploy**. Any change pushed to GitHub updates the app automatically.

---

## How to use it

The page has three columns of inputs. Change anything and the results update straight away.

| Section | Inputs |
| --- | --- |
| **The home** | Property type, built form (detached, terrace…), floor area, number of rooms, year built, region |
| **Fabric** | Wall efficiency, walls insulated, cavity walls, pitched roof, loft insulation (mm), % double/triple glazed |
| **Heating** | Main fuel, heating system, heating efficiency, hot water efficiency |

Underneath you get:

- **Predicted CO₂:** the estimate in tonnes per year, and how it compares with a typical home (2.4 t).
- **What would retrofitting save?** A bar chart of the upgrades, biggest saving first.
- **A table** with the new CO₂, the saving in tonnes and in % for each upgrade. If the home already has an upgrade (for example the glazing is already 100%), it says "Already done / no gain".

**Example to try:** a house built in 1900, wall efficiency "Very poor", walls not insulated, 0 mm loft insulation, 20% glazing, gas boiler. Then tick "Walls insulated" and watch the prediction drop.

---

## How it works

### 1. Loading the model

```python
bundle = joblib.load("epc_model.joblib")
model, COLS, DEFAULTS = bundle["model"], bundle["columns"], bundle["defaults"]
```

The saved file holds three things:

- `model`: the trained Gradient Boosting model.
- `COLS`: the 87 feature names in the exact order the model was trained on. The model needs its inputs in this order.
- `DEFAULTS`: the median value of every feature from the training data.

### 2. Starting from a typical home

```python
row = DEFAULTS.copy()
```

The model needs all 87 features, but the app only asks about the important ones. So it starts with a "typical" home (the medians) and then overwrites the features you set. Anything you don't set stays at the typical value.

### 3. Turning your inputs into features

The inputs are converted the same way we did in the notebook. For example:

```python
row["total_floor_area"] = area
row["walls_energy_eff"] = RATINGS[walls]       # "Very poor"..."Very good" -> 1...5
row["wall_insulated"]   = int(wall_ins)        # tick box -> 1 or 0
row["roof_energy_eff"]  = roof_rating(loft)    # mm of insulation -> a 1-5 rating
```

- Ratings use the same 1–5 scale as the notebook.
- Loft insulation in mm and glazing % are turned into a rating with simple rules (`roof_rating`, `glaze_rating`), since the model was trained with both the number and the rating.
- Categories like property type, region and fuel were one-hot encoded in training. `set_dummy()` sets all columns in that group to 0, then puts a 1 in the one you picked. The first category of each group (Bungalow, Detached, North East, electricity) has no column of its own, because it was dropped with `drop_first=True`. Picking it just leaves every column in the group at 0.

### 4. Making the prediction

```python
def predict(row):
    return float(np.expm1(model.predict(row[COLS].to_frame().T.astype(float))[0]))
```

- `row[COLS]` puts the features in the right order.
- The model predicts log(1 + CO₂), because that's what it was trained on.
- `np.expm1` turns it back into tonnes.

### 5. Working out the savings

```python
upgrades = {
    "Insulate walls": dict(wall_insulated=1, walls_energy_eff=4),
    "Loft insulation 270mm": dict(roof_ins_mm=270, roof_energy_eff=5),
    ...
}
```

For each upgrade, the app copies your home, changes only the features for that upgrade, and predicts again. The saving is the difference between the two predictions.

```python
r[k] = max(r[k], v)    # inside upgraded()
```

This line makes sure an upgrade can only make things better. If your walls are already rated "Good" (4) and the upgrade sets them to 4, nothing changes. Without it, an "upgrade" could lower a rating and make the prediction go up.

"All of the above" applies every upgrade together. The savings don't simply add up, because each upgrade leaves less to save for the next one.

### 6. Showing the results

- `st.metric` shows the predicted CO₂ and the difference from a typical home.
- The bar chart (Altair) shows the upgrades sorted by saving. Upgrades with no gain are left off the chart.
- `st.dataframe` shows the full table.

Streamlit re-runs the whole script from top to bottom every time you change an input. That's why the results update instantly.

---

## Limitations

- These are **model estimates** based on patterns in EPC data, not guaranteed savings. The model finds correlation, not cause and effect.
- The CO₂ figure on an EPC is itself calculated (SAP), not measured from real bills.
- It's **least accurate for solid-fuel and electrically heated homes** (around 18–34% typical error, against about 8% for gas).
- It tends to **predict too low for very high emitters** (above about 10 t/yr).
- Features the app doesn't ask about use typical values, so an unusual home may be predicted less well.
- It's meant to help decide which homes to look at first, not to replace a proper retrofit assessment.

---

## Common problems

| Problem | Fix |
| --- | --- |
| `FileNotFoundError: epc_model.joblib` | Run the last notebook cell to create it, and check it's in the same folder as `app.py`. |
| `ModuleNotFoundError` | The virtual environment isn't active, or the packages aren't installed. Run `source .venv/bin/activate`, then `pip install -r requirements.txt`. |
| Error or warning when loading the model | The scikit-learn version is different from the one used in the notebook. Use the same environment for both. |
| `streamlit: command not found` | Use `python -m streamlit run app.py` instead. |
| Port already in use | Another app is running. Stop it with `Ctrl + C`, or run `streamlit run app.py --server.port 8502`. |
| Online app shows an error | Open **Manage app** (bottom right) to see the logs. Usually a package is missing from `requirements.txt` or the Python version doesn't match. |
