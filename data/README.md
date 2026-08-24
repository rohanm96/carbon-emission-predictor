# Data

The dataset is **not committed**. Download it before training.

## Source

**Individual Carbon Footprint Calculation** — Kaggle, CC0 (public domain).
<https://www.kaggle.com/datasets/dumanmesut/individual-carbon-footprint-calculation>

Save it as:

```
data/raw/Carbon Emission.csv
```

## Shape

- **10,000 rows**
- **19 input columns + 1 target**
- Target: `CarbonEmission`, continuous, monthly kg CO₂e

## Columns

**Numeric (6)** — `Monthly Grocery Bill` (USD), `Vehicle Monthly Distance Km`,
`Waste Bag Weekly Count`, `How Long TV PC Daily Hour`,
`How Many New Clothes Monthly`, `How Long Internet Daily Hour`

**Set-valued (2)** — `Recycling` ∈ {Paper, Plastic, Metal, Glass},
`Cooking_With` ∈ {Stove, Oven, Microwave, Grill, Airfryer}.
Stored as string representations of lists, e.g. `"['Paper', 'Metal']"`.

**Categorical (11)** — `Body Type`, `Sex`, `Diet`, `How Often Shower`,
`Heating Energy Source`, `Transport`, `Vehicle Type`, `Social Activity`,
`Frequency of Traveling by Air`, `Waste Bag Size`, `Energy efficiency`

## Known quirks

- **`Vehicle Type` is null** whenever `Transport` is `public` or `walk/bicycle`.
  It is imputed from `Transport`, after which `Transport` is dropped as redundant.
- **`Monthly Grocery Bill` is denominated in USD.** The browser form collects INR
  and converts at the input boundary (`inference.INR_PER_USD`).

## Limitation

The dataset is **synthetically generated** — the target is a near-deterministic
function of the inputs. This is why cross-validated R² reaches 0.992 with a
fold standard deviation of only 0.0005. Treat model quality as a demonstration
of engineering and evaluation method, **not** as evidence of real-world
predictive skill. See the Limitations section of the root README.

