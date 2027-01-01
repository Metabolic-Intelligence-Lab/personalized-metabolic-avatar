# Personalized Metabolic Avatar

Code from the Metabolic Intelligence Lab (Università Cattolica del Sacro Cuore, Rome) for forecasting a person's body weight from their daily diary.

**The published studies**

- **The model (2022):** Abeltino A. et al., *Personalized Metabolic Avatar: A Data Driven Model of Metabolism for Weight Variation Forecasting and Diet Plan Evaluation*, Nutrients 14, 3520. **https://doi.org/10.3390/nu14173520**
- **The comparison of models (2023):** Abeltino A. et al., *Putting the Personalized Metabolic Avatar into Production: A Comparison between Deep-Learning and Statistical Models for Weight Prediction*, Nutrients 15, 1199. **https://doi.org/10.3390/nu15051199**

## In brief

The same diet does not have the same effect on everyone. A metabolic avatar is a small neural network trained on **one person's** diary: daily weight, energy balance, and grams of carbohydrates, proteins and lipids. It learns how that person's weight responds and can then

- forecast tomorrow's weight from the last seven days;
- explore "what if" questions, such as a week at 500 kcal/day below balance.

![Forecast and simulated diets on an invented person](figures/quickstart.png)

*Output of the example below. The diary is simulated: these are not study results.*

## Try it

Python 3.10 or later:

```bash
pip install -e .
python examples/quickstart.py
```

It takes well under a minute on an ordinary computer and needs no data: it creates the diary of an invented person, trains the avatar, forecasts the last week and simulates five diets.

With your own table:

```python
import pandas as pd
from pma import PMA

diary = pd.read_excel("diary.xlsx")   # one row per day, no missing values (needs openpyxl)
diary = diary[["weight", "energy_balance", "carbohydrates", "proteins", "lipids"]]

avatar = PMA("gru", units=100, epochs=100, batch_size=16, dropout=0.2, n_days=7)
avatar.upload_data(diary)
avatar.initialize_model()
avatar.train_model()
print(avatar.forecast())              # RMSE in kg, predicted and actual weights
```

Use `"lstm"` or `"transformer"` in place of `"gru"` for the other networks compared in the 2023 paper. The 2022 study followed each person for more than 300 days, the 2023 study for at least 100.

## What is in here

| Path | Content |
|---|---|
| `pma/recurrent.py` | GRU and LSTM: one recurrent layer, dropout, one output |
| `pma/transformer.py` | Transformer encoder |
| `pma/data.py`, `pma/base.py` | Scaling, seven-day windows, training, tuning, saving |
| `pma/simulation.py` | "What if" diets |
| `pma/synthetic.py` | The invented person used in the example and tests |
| `CHANGES.md` | What differs from the lab's internal code |

## What to expect, and what not to

- **The participants' data are not included**, because they are personal health data. The numbers in the papers therefore cannot be recomputed from this repository alone.
- The SARIMAX model of the 2023 paper, the energy-expenditure calculation and the energy-balance correction of the 2022 paper are not included. `energy_balance` must be computed beforehand.
- `simulation.py` and `synthetic.py` were written for this release. The first follows the method described in the 2022 paper; it is not the original script.
- Forecasts depend on the person, the diary and the training run. Diets far from what the person has actually eaten are extrapolations.
- This is research software, **not a medical device**. It must not be used to prescribe a diet or to make clinical decisions.
- A trained avatar is derived from someone's health data: treat saved models as personal data too.

## Cite

If you use this code, please cite the papers above. `CITATION.cff` has the full references.

## Licence

MIT, see `LICENSE`.

---

[Metabolic Intelligence Lab](https://www.metabolicintelligence.org) · [Other projects](https://github.com/Metabolic-Intelligence-Lab)
