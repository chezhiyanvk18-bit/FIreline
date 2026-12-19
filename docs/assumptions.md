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
