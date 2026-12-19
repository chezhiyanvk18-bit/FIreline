"""Lead: paired baseline vs optimised over seeds. STUB.
Metrics are defined ONLY here.
  burned_ha        cells in state 1 or 2 at end
  containment_min  first step with 0 burning * 10 (report cap + flag if hit)
  resources        total suppression/firebreak actions
  travel_m         sum of cells moved * 100
  time_to_response first action step - ignition step
Output columns: seed, strategy, scenario, burned_ha, containment_min, resources, travel_m
"""
COLUMNS = ["seed", "strategy", "scenario", "burned_ha", "containment_min", "resources", "travel_m"]

def main():
    raise NotImplementedError("Harness skeleton due hours 3-4")

if __name__ == "__main__":
    main()
