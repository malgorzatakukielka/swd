import geopandas as gpd
from pathlib import Path

RAW_GEO_PATH = Path("data/raw/powiaty-max.geojson")
PROCESSED_GEO_PATH = Path("data/processed/powiaty_clean.geojson")

def prepare_geojson():
    gdf = gpd.read_file(RAW_GEO_PATH)
    
    print(f"Wczytano jednostek: {len(gdf)}")
    print("Dostępne kolumny:", gdf.columns.tolist())
    
    gdf["teryt"] = gdf["id"].astype(str).str.zfill(4)
    
    # Uproszczenie geometrii (tolerancja 0.001 stopnia)
    gdf["geometry"] = gdf["geometry"].simplify(tolerance=0.001, preserve_topology=True)
    
    gdf = gdf[["teryt", "nazwa", "geometry"]]
    
    PROCESSED_GEO_PATH.parent.mkdir(parents=True, exist_ok=True)
    gdf.to_file(PROCESSED_GEO_PATH, driver="GeoJSON")
    print(f"Zapisano zoptymalizowany plik w: {PROCESSED_GEO_PATH}")

if __name__ == "__main__":
    prepare_geojson()