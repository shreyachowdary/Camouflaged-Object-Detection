# Interactive Geospatial Analysis with Python & Folium

A compact, hands-on project that demonstrates interactive geospatial visualization using Python and Folium through two case studies: **San Francisco crime clustering** and a **world choropleth** showing migration to Canada.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Repository Structure](#repository-structure)
- [Data Sources](#data-sources)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Examples & Outputs](#examples--outputs)
- [Development & Contribution](#development--contribution)
- [License & Contact](#license--contact)

## Overview

This repository contains code and assets to:

- **Visualize high-density point data** using MarkerCluster (San Francisco crime incidents).
- **Produce choropleth maps** from tabular data bound to GeoJSON geometries (migration to Canada).

The focus is on reproducible, easy-to-run notebooks/scripts that produce interactive HTML maps viewable in any browser.

## Features

- Interactive Leaflet maps via Folium
- Marker clustering for dense point datasets
- Choropleth generation from Pandas DataFrames and GeoJSON
- Pop-ups and simple styling for improved exploration
- Minimal, dependency-light Python code so maps can be generated locally

## Repository Structure

```
├── notebooks/
│   ├── sf_crime_analysis.ipynb      # Clustered SF crime map
│   └── migration_choropleth.ipynb   # World choropleth for Canada migration
├── data/
│   ├── sf_crime_2016.csv
│   ├── migration_to_canada_1980_2013.csv
│   └── world_countries.geojson
├── images/
│   ├── sf_crime_map.png             # Screenshot (optional)
│   └── world_choropleth.png        # Screenshot (optional)
├── scripts/
│   └── generate_maps.py            # CLI script to generate maps
├── requirements.txt
└── README.md
```

## Data Sources

- **San Francisco Police Department (SF Open Data)** — crime incidents (2016). Please verify license/usage and remove any sensitive fields before publishing.
- **United Nations / public migration data** (1980–2013) — aggregated to country-to-country flows.
- **World GeoJSON** — Natural Earth–derived files (public domain).

## Requirements

- Python 3.8+ recommended
- Key Python libraries:
  - `pandas`
  - `folium`
  - `numpy`
  - `jupyter` (for running notebooks, optional)

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/yourusername/Geospatial-Analysis.git
   cd Geospatial-Analysis
   ```

2. Create a virtual environment (recommended) and install dependencies:
   ```bash
   python -m venv .venv
   # macOS/Linux:
   source .venv/bin/activate
   # Windows (PowerShell):
   .venv\Scripts\activate

   pip install -r requirements.txt
   ```

   Or install directly:
   ```bash
   pip install pandas folium numpy jupyter
   ```

## Usage

### Notebooks

1. Start Jupyter:
   ```bash
   jupyter notebook
   ```
2. Open the notebooks in `notebooks/` (e.g., `sf_crime_analysis.ipynb`) and run the cells.
3. The notebooks generate interactive maps and save them as HTML files in the project root.

### Script

Run the script to generate maps from the command line:

```bash
python scripts/generate_maps.py
```

**Arguments:**

| Argument | Description |
|----------|-------------|
| `--map`, `-m` | `sf_crime`, `migration`, or `all` (default: `all`) |
| `--output-sf`, `-o` | Output path for SF crime map (default: `sf_crime_map.html`) |
| `--output-migration` | Output path for migration choropleth (default: `world_choropleth.html`) |

**Examples:**

```bash
# Generate both maps (default)
python scripts/generate_maps.py

# Generate only SF crime map
python scripts/generate_maps.py -m sf_crime

# Generate only migration choropleth
python scripts/generate_maps.py -m migration

# Custom output paths
python scripts/generate_maps.py -o output/sf_map.html --output-migration output/migration.html
```

### Viewing Generated Maps

The notebooks/scripts save HTML files (e.g., `sf_crime_map.html`, `world_choropleth.html`). Open them in any web browser for full interactivity.

## Examples & Outputs

- **SF Crime Map**: Clustered markers by crime category with pop-ups showing details (category, description, district, date).
- **World Choropleth**: Countries colored by total migration to Canada (1980–2013), with hover highlighting.

## Development & Contribution

Contributions are welcome. Please ensure any new data sources are properly attributed and licensed.

## License & Contact

- **Contact**: [Your GitHub username]
- **Acknowledgements**:
  - [Folium](https://python-visualization.github.io/folium/) (Leaflet.js) for interactive maps
  - Public data providers (SF Open Data, UN / migration datasets)
  - [Natural Earth](https://www.naturalearthdata.com/) for world country geometries
