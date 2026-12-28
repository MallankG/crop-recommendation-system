# FASAL: Crop Recommendation Dashboard

Draw a field on a map and get the crops that suit it best, with plain-language reasons.

Live demo: https://crop-recommendation-system-research.vercel.app/

This is the web dashboard for our research paper **"FASAL: Ensemble Crop Recommendation using Google Earth Engine and XAI"**, ICERECT 2025 (IEEE).
Authors: Maithili Divecha, Mallank Gogri, Priyansh Shah, Lakshya Joshi, Savyasaachi Pandit, Neha Katre.

![The dashboard: a world map to draw a field on, and an analysis panel with automatic or manual soil nutrient input](docs/images/map-and-analysis-panel.png)

## What it does

- You draw a polygon (a closed shape) on a map to pick a region.
- The backend reads satellite and weather data for that region:
  - **NDVI** (Normalized Difference Vegetation Index): a number from satellite images that shows how green and healthy the plants are. It comes from Sentinel-2 images through Google Earth Engine.
  - Temperature, rainfall and soil moisture.
- An ML model ranks the most suitable crops and shows a probability for each.
- **LIME** (a method that shows which inputs pushed a prediction up or down) gives feature importance for each crop, and an LLM turns that into a short, farmer-friendly explanation.
- Past regions are saved in your browser, and you can export a PDF report.

## How it works

1. The Next.js dashboard sends the region to the Flask backend: `POST /predict` with `{ roi: [[lng, lat], ...] }`.
2. The backend returns NDVI, weather values, the satellite image and the crop ranking right away, plus a `task_id`.
3. The slower parts (LIME and the LLM explanation) run in the background. The dashboard polls `GET /task-status/<task_id>` every 2 seconds and fills them in when ready.

The model in the paper is a soft-voting ensemble (it averages the predicted probabilities) of Random Forest, SVC and Gradient Boosting, trained on 7 soil and weather features across 22 crop classes.

## Tech stack

- Frontend: Next.js 15, React 19, TypeScript, Tailwind CSS
- Map: Leaflet with react-leaflet and leaflet-draw
- PDF export: jsPDF
- Backend (not in this repo, see below): Python, Flask, Google Earth Engine, LIME, Groq (LLaMA 3)

## Run it locally

This repo holds the frontend only. The Flask backend and the trained model files are kept out of git, so you need a running backend that serves `/predict` and `/task-status/<task_id>`. The backend reads `GROQ_API_KEY`, `OPENWEATHER_API_KEY` and `EARTH_ENGINE_PROJECT` from its own `.env`.

1. Install dependencies (the repo has both lock files, use one):
   ```sh
   pnpm install
   # or
   npm install
   ```
2. Create `.env.local` and point it at the backend:
   ```
   NEXT_PUBLIC_BACKEND_URL=<your backend URL>
   ```
3. Start the dev server:
   ```sh
   pnpm dev
   # or
   npm run dev
   ```
   Then open http://localhost:3000.

Other scripts: `build`, `start`, `lint` (see `package.json`).

## Project structure

```
app/
  page.tsx                  Home page, renders the dashboard
  layout.tsx                Root layout and fonts
  globals.css               Global styles
  api/batch-predict/        API route that runs many regions one after another
components/
  dashboard.tsx             Page state, calls the backend, polls background tasks
  map-component.tsx         Leaflet map with polygon drawing
  analysis-panel.tsx        NPK input, results tabs, saved regions, PDF export
  header.tsx, info-tooltip.tsx, loading-overlay.tsx
lib/
  types.ts                  Shape of the backend response
  utils.ts                  Tailwind class helper
```

## Why

Farmers often pick crops by habit, not by what their land and weather can support. Soil tests and expert advice are not always easy to get. This project uses free satellite data and an ML model to suggest suitable crops for any field you can draw on a map, and explains the choice in simple words so the farmer can trust it.

## What I learned

- Pulling satellite data (Sentinel-2 NDVI) for any drawn region with Google Earth Engine.
- Combining several models in a soft-voting ensemble to get steadier predictions than one model alone.
- Making ML results explainable with LIME, then using an LLM to turn feature weights into plain language.
- Keeping the UI fast by returning the main result first and running slow work in the background, with the frontend polling for updates.
- Using Leaflet in Next.js by loading the map only in the browser (dynamic import with `ssr: false`).

## License

MIT License with Claude Restriction. See [LICENSE](LICENSE).
