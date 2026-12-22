import geopandas as gpd
import pandas as pd
from pathlib import Path


def norm_name(s: str) -> str:
    s = str(s).lower().strip()
    for p in ["powiat m. st. ", "powiat m. ", "powiat ", "m. st. ", "m. "]:
        if s.startswith(p):
            s = s[len(p):]
    return s.strip()


# Dokładne współrzędne (lon, lat) dla 10 par powiatów o identycznych nazwach w Polsce
DISAMBIGUATION_COORDS = {
    ("bielski", 23.1, 52.8): "2003",      # Bielsk Podlaski (podlaskie)
    ("bielski", 19.0, 49.8): "2402",      # Bielsko-Biała (śląskie)
    ("brzeski", 17.5, 50.8): "1601",      # Brzeg (opolskie)
    ("brzeski", 20.6, 50.0): "1202",      # Brzesko (małopolskie)
    ("grodziski", 16.4, 52.2): "3005",    # Grodzisk Wielkopolski (wielkopolskie)
    ("grodziski", 20.6, 52.1): "1405",    # Grodzisk Mazowiecki (mazowieckie)
    ("krośnieński", 15.1, 52.0): "0802",  # Krosno Odrzańskie (lubuskie)
    ("krośnieński", 21.7, 49.6): "1807",  # Krosno (podkarpackie)
    ("nowodworski", 19.1, 54.2): "2210",  # Nowy Dwór Gdański (pomorskie)
    ("nowodworski", 20.7, 52.4): "1414",  # Nowy Dwór Mazowiecki (mazowieckie)
    ("opolski", 22.0, 51.1): "0612",      # Opole Lubelskie (lubelskie)
    ("opolski", 17.9, 50.7): "1609",      # Opole (opolskie)
    ("ostrowski", 17.8, 51.6): "3017",    # Ostrów Wielkopolski (wielkopolskie)
    ("ostrowski", 21.9, 52.8): "1416",    # Ostrów Mazowiecka (mazowieckie)
    ("średzki", 16.6, 51.2): "0218",      # Środa Śląska (dolnośląskie)
    ("średzki", 17.3, 52.2): "3025",      # Środa Wielkopolska (wielkopolskie)
    ("świdnicki", 16.5, 50.8): "0219",    # Świdnica (dolnośląskie)
    ("świdnicki", 22.7, 51.2): "0617",    # Świdnik (lubelskie)
    ("tomaszowski", 23.4, 50.4): "0618",  # Tomaszów Lubelski (lubelskie)
    ("tomaszowski", 20.0, 51.5): "1016",  # Tomaszów Mazowiecki (łódzkie)
}

# Jawne nadpisania dla historycznych lub niestandardowych nazw
EXPLICIT_OVERRIDES = {
    "powiat jeleniogórski": "0206",  # obecnie powiat karkonoski
    "powiat Wałbrzych": "0265",      # miasto na prawach powiatu Wałbrzych
}


def build_clean_geojson():
    gdf = gpd.read_file("data/raw/powiaty-max.geojson")
    gdf["geometry"] = gdf["geometry"].simplify(tolerance=0.002, preserve_topology=True)

    df_gus = pd.read_csv("data/raw/gus_powiaty.csv", dtype={"teryt": str})
    df_gus["teryt"] = df_gus["teryt"].str.zfill(4)
    gus_units = df_gus[["teryt", "nazwa_gus"]].drop_duplicates(subset=["teryt"]).copy()

    gus_units["is_city"] = gus_units["teryt"].str[2:4].astype(int) >= 61
    gus_units["base_name"] = gus_units["nazwa_gus"].apply(norm_name)

    cleaned_after_powiat = gdf["nazwa"].str.replace(r"^powiat\s+(m\.\s*st\.\s*|m\.\s*)?", "", regex=True)
    gdf["is_city"] = cleaned_after_powiat.str[0].str.isupper()
    gdf["base_name"] = gdf["nazwa"].apply(norm_name)

    unique_gus = gus_units.drop_duplicates(subset=["base_name", "is_city"], keep=False)
    lookup_unique = {
        (row.base_name, row.is_city): row.teryt
        for row in unique_gus.itertuples()
    }

    # Rzutowanie na układ metryczny EPSG:2180 (PUWG 1992) dla dokładnych centroidów bez ostrzeżeń
    centroids_wgs84 = gdf.to_crs(epsg=2180).geometry.centroid.to_crs(epsg=4326)
    assigned_teryt = []

    for idx, row in gdf.iterrows():
        if row["nazwa"] in EXPLICIT_OVERRIDES:
            assigned_teryt.append(EXPLICIT_OVERRIDES[row["nazwa"]])
            continue

        key = (row["base_name"], row["is_city"])
        if key in lookup_unique:
            assigned_teryt.append(lookup_unique[key])
            continue

        lon, lat = centroids_wgs84.loc[idx].x, centroids_wgs84.loc[idx].y
        best_teryt = None
        best_dist = 1e9
        for (d_name, d_lon, d_lat), d_teryt in DISAMBIGUATION_COORDS.items():
            if d_name == row["base_name"]:
                dist = (lon - d_lon) ** 2 + (lat - d_lat) ** 2
                if dist < best_dist:
                    best_dist = dist
                    best_teryt = d_teryt
        assigned_teryt.append(best_teryt)

    gdf["teryt"] = assigned_teryt
    out_gdf = gdf[["teryt", "nazwa", "geometry"]].copy()

    Path("data/processed").mkdir(parents=True, exist_ok=True)
    out_gdf.to_file("data/processed/powiaty_clean.geojson", driver="GeoJSON")

    matched = out_gdf["teryt"].notna().sum()
    unique_matched = out_gdf["teryt"].nunique()
    print(f"Zapisano powiaty_clean.geojson: dopasowano {matched}/380 (unikalnych TERYT: {unique_matched}/380).")


if __name__ == "__main__":
    build_clean_geojson()