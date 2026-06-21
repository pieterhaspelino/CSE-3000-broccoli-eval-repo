# MoSCoW grid definitions

Two broccoli vision deployment use cases, with MUST / SHOULD / COULD priorities
per (metric, condition) cell. The paper body table is condensed; this file is
the full working grid the body table is condensed from.

## Use cases

### Case A : end-of-life-cycle harvest decision

The model is deployed at the end of the growth cycle to decide which heads to
harvest on a given pass. Target population is mature heads at or near the
marketable range. Blok 2021 serves this case. Deployment context: tractor-
mounted RGB-D at fixed mounting, controllable daytime window.

### Case B : whole-cycle growth monitoring

The model is deployed across the full life cycle to track each head's size
trajectory from emergence to harvest, with longitudinal-consistency
requirements on the growth increment. Mateijsen 2025 serves this case;
Zhang 2024 partially. Deployment context: repeated weekly or multi-weekly
passes across time of day and seasonal weather.

## Grid

| Metric | Condition | Case A | Case B | Varoquaux 2023 supports? |
|---|---|:---:|:---:|:---:|
| Detection rate / F1 | small bin (<100 mm)           | could  | MUST   | yes |
| Detection rate / F1 | medium + large bins           | MUST   | MUST   | yes |
| Visible-mask IoU    | small bin                     | could  | MUST   | yes |
| Diameter MAE        | small bin                     | could  | MUST   | yes |
| Diameter MAE        | stratified by leaf occlusion  | SHOULD | SHOULD | yes |
| Diameter MAE        | stratified by time of day     | could  | SHOULD | yes |
| Harvest-day deviation (days) | ---                  | SHOULD | MUST   | --- |

## Caveats

- **F1 priority depends on harvest mechanism.** If individual broccoli heads
  are harvested selectively, a per-plant detection miss is a missed economic
  event and F1 must be high. If harvest happens region-wise rather than
  plant-wise, a per-plant detection miss is partly absorbed at the field-
  aggregate level and F1 matters less.
- **Cluster bootstrap CIs are implicit on every MUST and SHOULD cell.**
  Varoquaux 2023 §3.1.3 motivates plant-level clustering.
- **Cells outside the use case scope are not reported as failures; they are
  marked "could" or omitted.**

## Status

This grid is the working draft. The paper body shows a placeholder marked
"work in progress" pending further validation with broccoli vision practitioners.
