import time
import requests
import pandas as pd
from pathlib import Path

BASE_URL = "https://bdl.stat.gov.pl/api/v1"
HEADERS = {"Accept": "application/json"}


def search_variables(query: str, limit: int = 15) -> pd.DataFrame:
    """Pomocnicza funkcja do wyszukiwania ID zmiennych w BDL GUS po nazwie."""
    url = f"{BASE_URL}/variables/search"
    params = {"name": query, "lang": "pl", "page-size": limit}
    resp = requests.get(url, params=params, headers=HEADERS, timeout=20)
    resp.raise_for_status()
    results = resp.json().get("results", [])

    rows = []
    for item in results:
        rows.append({
            "id": item["id"],
            "nazwa": f"{item.get('subjectName', '')} -> {item.get('n1', '')} -> {item.get('n2', '')}".strip(" ->"),
            "jednostka": item.get("measureUnitName", ""),
            "lata": f"{item.get('years', ['?'])[0]}-{item.get('years', ['?'])[-1]}",
            "poziom": item.get("level", "")  # poziom 5 = powiaty (im niższy numer, tym większa szczegółowość)
        })
    return pd.DataFrame(rows)


def fetch_variable_for_powiaty(var_id: int, var_code: str, years: list[int]) -> pd.DataFrame:
    """Pobiera jedną zmienną dla wszystkich 380 powiatów (unit-level=5) i podanych lat."""
    url = f"{BASE_URL}/data/by-variable/{var_id}"
    params = [
        ("unit-level", 5),
        ("page-size", 100),
        ("lang", "pl"),
    ] + [("year", y) for y in years]

    all_records = []
    page = 0

    while True:
        current_params = params + [("page", page)]
        resp = requests.get(url, params=current_params, headers=HEADERS, timeout=30)

        # Obsługa limitu zapytań (HTTP 429) bez klucza API
        if resp.status_code == 429:
            print("Limit zapytań API GUS - czekam 10 sekund...")
            time.sleep(10)
            continue

        resp.raise_for_status()
        payload = resp.json()
        results = payload.get("results", [])

        if not results:
            break

        for unit in results:
            gus_id = unit["id"]  # np. "042414778000"
            teryt = gus_id[2:4] + gus_id[7:9]  # wycięcie 4-cyfrowego TERYT: "2478"
            for val_entry in unit.get("values", []):
                all_records.append({
                    "teryt": teryt,
                    "nazwa_gus": unit["name"],
                    "rok": int(val_entry["year"]),
                    var_code: val_entry["val"]
                })

        # Sprawdzenie czy są kolejne strony wyników
        if "next" not in payload.get("links", {}):
            break

        page += 1
        time.sleep(1.2)  # bezpieczna pauza dla publicznego API

    return pd.DataFrame(all_records)


if __name__ == "__main__":
    # 1. Szybki test wyszukiwania ID dla bezrobocia i wynagrodzeń:
    print("Wyszukiwanie ID dla 'stopa bezrobocia':")
    df_search = search_variables("stopa bezrobocia rejestrowanego")
    print(df_search[["id", "nazwa", "jednostka", "lata"]].to_string(index=False))

    # 2. Przykładowe pobranie zmiennej (ID 60270 to stopa bezrobocia rejestrowanego ogółem)
    print("\nPobieranie danych dla 380 powiatów...")
    df_test = fetch_variable_for_powiaty(var_id=60270, var_code="X1_bezrobocie", years=[2022, 2023, 2024])
    print(f"Pobrano wierszy: {len(df_test)}, unikalnych powiatów: {df_test['teryt'].nunique()}")
    print(df_test.head())