# Assumptions and calibration log

## Modelling choices (simulator v1)
- Probabilistic 8-neighbour CA, Rothermel-informed (not full Rothermel/FARSITE/WRF-Fire).
- Angles: 0 = north, clockwise. wind_dir = direction wind blows FROM; push direction = wind_dir + 180.
- Wind factor: exp(k_w * wind_speed * cos(theta)), theta = spread bearing - push direction.
- Slope: taken at the SOURCE (burning) cell. Uphill = aspect + 180, assuming aspect = direction the
  slope faces downhill. slope_along = slope * cos(spread bearing - uphill); clipped to +/-45 deg before tan().
  ** Verify against the real dataset's aspect definition (hour 4) and update here. **
- Moisture factor uses the TARGET cell: max(0, 1 - moisture/m_ext). Fuel factor = target fuel_load (0 = cannot burn).
- Ignition: independent Bernoulli trial per (burning neighbour, target), p = 1 - exp(-ROS*step_min/dist).
- Burn duration: round(t_burn_min + fuel_load*(t_burn_max - t_burn_min)) steps, then state 2.
- Suppress: sets (2r+1)^2 neighbourhood (excluding burnt cells) to state 3, extinguishing fire. Firebreak: unburnt cell -> 3, fuel zeroed.
- Actions are applied before spread within a step.
- Ember spotting: NOT implemented (cut-list item #1); config flag reserved.

## Calibration log
- v1 placeholder: R0=0.5, k_w=0.1, k_s=1.0, m_ext=0.3 (on a uniform test plane, moisture 0.1).
- Finding: the CA has a sharp percolation threshold. On a uniform dry plane R0>=1 burns the entire map;
  R0=0.4-0.5 gives partial burns; very low R0 fizzles out. At R0=0.5 the front is slow (a full
  burn-out can exceed the 288-step cap), flagged via FireSim.capped. Real calibration on grid.npz
  (hours 4-6) must tune R0 / k_w against the real fuel and moisture distribution and any historical fire sizes.
- Performance: ~0.3 ms per step on 64x64.

## Integration of Members B and C (this branch)
- **Scenario calibration (changed from placeholders).** `R0` 0.5 -> 1.5 and `m_ext` 0.3 -> 1.0. With the placeholders only ~30% of cells could burn
  (moisture is uniform 0..1), below the percolation threshold, so every fire died at ~1 ha and there was nothing to contain. These values are
  chosen to give fires from small to large (steady median ~16 ha, high-wind mean ~900 ha without suppression). They are NOT fitted to real fires: no
  historical fire data exists in the repo. Say "calibrated scenario", never "validated".
- `wind_shift.at_step` 30 -> 10: fires last ~15-20 steps, so a shift at 30 never happened and `wind_shift` equalled `steady`.
- Ignition cells (evaluate.py) must carry fire: fuel_load >= 0.2 and moisture < m_ext.
- Unit parameters (5 units, speed 2, capacity 3, cooldown 2) are the Lead's placeholders, not dataset values; `refill_steps: 3` is an added assumption.
  Units start at stations on the top edge and return there to refill. Response time is ~16 steps, about as long as a small fire lasts.
- **Wind convention:** `state["wind_dir"]` (added to FireSim states) is the direction wind blows FROM, 0 = north, clockwise. Member C's code used a
  "direction toward, 0 = east" convention; the planner now converts (tested in tests/test_agents.py).
- Planner risk map: `slope` is normalised to 0..1 (degrees / 45) because the movement cost assumed that scale. The planner sees only the current
  state, the Monte Carlo forecast (which does not know about a later wind shift) and Member B's risk prior.
- The 1-cell `firebreak` action is dominated by `suppress` (3x3, same cost) in this simulator; the tuner may switch pre-emptive actions to suppress.
- **Member B's model** is a Random Forest trained on SYNTHETIC heuristic labels: its "metrics" would only measure the heuristic, so none are reported.
  `burn_probability` is a real FireSim Monte Carlo; `risk_prior.npy` is normalise(ignition_prob * fuel_load * (1 + slope/30)).
- The raw terrain/weather look synthetic (see docs/data_quality_report.md).

## Results (python -m src.evaluate, seeds 100-129, tuned on seeds 0-9; see results/summary.csv, wilcoxon.csv)
| Scenario | Burned ha baseline | Burned ha optimised | Containment min baseline / optimised | Paired Wilcoxon p |
|---|---|---|---|---|
| high_wind | 112.6 | 23.2 | 494 / 296 | 0.59 (heavy-tailed, n=30: not significant) |
| steady | 4.4 | 5.2 | 175 / 184 | 0.011 (optimised slightly worse) |
| two_ignite | 9.2 | 9.9 | 213 / 226 | 0.010 (optimised slightly worse) |
| wind_shift | 5.5 | 5.6 | 179 / 192 | 0.17 (no difference) |

Honest reading: the optimised planner uses fewer actions and less travel everywhere and burns far less in the large-fire scenario, but it does NOT beat
the baseline on small fires (units arrive after ~16 steps, when small fires are nearly out). The playbook's default weights were ~2x WORSE than baseline
on this simulator; weights were re-tuned (25 random-search samples only, so under-tuned). The high-wind gain is large but not statistically significant at n=30.
