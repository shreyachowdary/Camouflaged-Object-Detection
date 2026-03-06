#!/usr/bin/env python
"""
Generate interactive geospatial maps from the command line.
Produces: SF crime clustered map and world migration choropleth.
"""
import argparse
import os
import sys

# Add project root to path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)


def generate_sf_crime_map(output_path: str = None) -> str:
    """Generate SF crime clustered map."""
    import pandas as pd
    import folium
    from folium.plugins import MarkerCluster

    data_path = os.path.join('data', 'sf_crime_2016.csv')
    df = pd.read_csv(data_path)
    df = df.dropna(subset=['X', 'Y'])
    df = df[(df['X'] != 0) & (df['Y'] != 0)]

    sf_center = [37.7749, -122.4194]
    m = folium.Map(location=sf_center, zoom_start=12, tiles='CartoDB positron')
    marker_cluster = MarkerCluster(name='Crime Incidents').add_to(m)

    category_colors = {
        'LARCENY/THEFT': 'blue',
        'ASSAULT': 'red',
        'VANDALISM': 'orange',
        'ROBBERY': 'darkred',
        'DRUG/NARCOTIC': 'green',
        'BURGLARY': 'purple'
    }

    for _, row in df.iterrows():
        color = category_colors.get(row['Category'], 'gray')
        popup_html = (
            f"<b>Category:</b> {row['Category']}<br>"
            f"<b>Description:</b> {row['Descript']}<br>"
            f"<b>District:</b> {row['PdDistrict']}<br>"
            f"<b>Date:</b> {row['Dates']}"
        )
        folium.CircleMarker(
            location=[row['Y'], row['X']],
            radius=5,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.6,
            popup=folium.Popup(popup_html, max_width=250)
        ).add_to(marker_cluster)

    folium.LayerControl().add_to(m)
    out = output_path or 'sf_crime_map.html'
    m.save(out)
    return out


def generate_migration_choropleth(output_path: str = None) -> str:
    """Generate world choropleth for migration to Canada."""
    import json
    import pandas as pd
    import folium

    data_path = os.path.join('data', 'migration_to_canada_1980_2013.csv')
    geojson_path = os.path.join('data', 'world_countries.geojson')

    df = pd.read_csv(data_path)
    df['Migration'] = df['Total']
    migration_data = df[['ISO3', 'Country', 'Migration']].copy()

    with open(geojson_path, 'r', encoding='utf-8') as f:
        geojson_data = json.load(f)

    m = folium.Map(location=[20, 0], zoom_start=2, tiles='CartoDB positron')
    folium.Choropleth(
        geo_data=geojson_data,
        data=migration_data,
        columns=['ISO3', 'Migration'],
        key_on='feature.properties.ISO_A3',
        fill_color='YlGnBu',
        fill_opacity=0.7,
        line_opacity=0.2,
        legend_name='Migration to Canada (1980-2013)',
        highlight=True
    ).add_to(m)

    out = output_path or 'world_choropleth.html'
    m.save(out)
    return out


def main():
    parser = argparse.ArgumentParser(description='Generate interactive geospatial maps')
    parser.add_argument(
        '--map', '-m',
        choices=['sf_crime', 'migration', 'all'],
        default='all',
        help='Which map(s) to generate'
    )
    parser.add_argument(
        '--output-sf', '-o',
        default='sf_crime_map.html',
        help='Output path for SF crime map'
    )
    parser.add_argument(
        '--output-migration',
        default='world_choropleth.html',
        help='Output path for migration choropleth'
    )
    args = parser.parse_args()

    if args.map in ('sf_crime', 'all'):
        path = generate_sf_crime_map(args.output_sf)
        print(f"SF crime map saved to {path}")
    if args.map in ('migration', 'all'):
        path = generate_migration_choropleth(args.output_migration)
        print(f"Migration choropleth saved to {path}")


if __name__ == '__main__':
    main()
