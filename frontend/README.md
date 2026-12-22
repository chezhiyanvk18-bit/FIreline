# FIRELINE — React Wildfire Intelligence Dashboard

A React + Vite interactive frontend prototype based on the Ooty Hacks 2026 Mission 01, Member D visualisation playbook.

## Run locally

```bash
npm install
npm run dev
```

Open the local URL printed by Vite (normally http://localhost:5173).

For a production build:

```bash
npm run build
npm run preview
```

## Included screens

- **Live simulation:** 64 × 64 grid, playback, timeline, scenario and seed controls, environmental panel, unit markers, risk overlay.
- **Compare:** baseline and optimised comparison view and burned-area trend chart.
- **Results:** performance cards, charts and CSV export example.
- **Risk & model:** vulnerability, ignition-probability and burn-probability layers, priority regions and feature-importance illustration.
- **Data quality:** expected grid/weather data contracts from the playbook.
- **Local updates:** device-only reports when Supabase is not configured; shared, location-assigned officer reporting when it is.

## Shared forest-officer reporting (Supabase)

The shared workflow needs a Supabase project; browser storage alone cannot sync reports between devices.

1. Create a Supabase project and enable email/password sign-in. In Authentication settings, set the site's local URL (normally `http://localhost:5173`) and decide whether email confirmation is required.
2. In the Supabase SQL Editor, run [`supabase/schema.sql`](./supabase/schema.sql).
3. Sign up your own account in Fireline, then promote that account to administrator in the SQL Editor:

   ```sql
   update public.profiles
   set role = 'admin'
   where id = (select id from auth.users where email = lower('your-admin-email@example.com'));
   ```

4. Copy `.env.example` to `.env.local` and set `VITE_SUPABASE_URL` and `VITE_SUPABASE_ANON_KEY` from the Supabase project's API settings. Use only the project's public anon/publishable key in the browser; never put a service-role key in Vite environment variables.
5. Sign out and back in after promoting the administrator, then restart `npm run dev` after adding environment variables. Create individual officer accounts from the Local updates page. The admin assigns each officer to an exact location, then enables that location to notify signed-in officers and accept reports.

While access is enabled, officers assigned to that location can submit shared reports and the central Local updates view is limited to monitoring/export for that location. Disable access to close officer reporting. Reports remain available to the control centre. Access notifications are in-app and require the officer's dashboard to be open; this setup does not provide background push notifications or offline sync while disconnected.

Without both Supabase environment variables, Local updates remains device-only. The shared workflow requires the SQL schema and project credentials to be configured; it does not pretend local browser reports are synchronized.

## Important: demo data vs real integration

The current UI uses deterministic mock data so it can be developed before the simulator and ML modules are ready. It is **not** a trained wildfire predictor and the result numbers are illustrative. Replace the mock generator and sample metrics before presenting actual performance claims.

## Integration contract suggested for the team

The playbook specifies:

- `data/processed/grid.npz`: 64 × 64 arrays for `elevation`, `slope`, `aspect`, `fuel_load`, `fuel_type`, `moisture`, `risk_prior`.
- `data/processed/weather.csv`: `step`, `wind_speed`, `wind_dir`, `temp_c`, `humidity_pct`.
- Fire state values: `0` unburnt, `1` burning, `2` burnt, `3` suppressed/firebreak.
- One grid cell = 100 m × 100 m = 1 hectare; one step = 10 minutes.

Recommended API payload from the backend to this frontend:

```json
{
  "step": 12,
  "fire_grid": [[0, 1], [2, 0]],
  "risk_prior": [[0.2, 0.8], [0.7, 0.1]],
  "burn_probability": [[0.1, 0.9], [0.4, 0.2]],
  "units": [{"id": "ENG-01", "row": 20, "col": 15}],
  "weather": {"wind_speed": 18, "wind_dir": 90, "temp_c": 34, "humidity_pct": 28}
}
```

The example arrays above are shortened for readability; the real grid arrays must be 64 × 64. Agree the final endpoint and schema with the simulator, predictive AI and planner owners before wiring it in.

## Notes

- No map tiles or remote fonts are required. The grid is rendered locally.
- The charts use Recharts; icons use Lucide React.
- The PDF's original Streamlit run command applies to its Python reference dashboard. This project is the React implementation requested by the team, so use the Vite commands above.
