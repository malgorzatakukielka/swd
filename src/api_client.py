import time
from pathlib import Path
import pandas as pd
import requests

BASE_URL = "https://bdl.stat.gov.pl/api/v1"
HEADERS = {
    "Accept": "application/json",
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
}

ALL_VARIABLES = {
    # 1. Rynek pracy
    "X1_bezrobocie": 60270,             # Stopa bezrobocia rejestrowanego [%] (D)
    "X2_wynagrodzenie": 64429,          # Przeciętne wynagrodzenia brutto (Polska=100) [%] (S)
    "X3_dlugotrwale_bezrob": 79228,     # Bezrobotni długotrwale w % bezrobotnych ogółem [%] (D)
    "X4_udzial_bezrobotnych": 79214,    # Udział bezrobotnych w ludności w wieku produkcyjnym [%] (D)

    # 2. Przedsiębiorczość i rozwój gospodarczy
    "X5_regon_ogolem": 60530,           # Podmioty REGON na 10 tys. ludności (S)
    "X6_regon_nowe": 634123,            # Jednostki nowo zarejestrowane REGON na 10 tys. ludności (S)
    "X7_inwestycje_przeds": 397832,     # Nakłady inwestycyjne przedsiębiorstw na 1 mieszk. [zł] (S)
    "X8_regon_wykreslone_raw": 271513,  # Podmioty z P3007 (ogółem) -> przeliczymy na 10 tys. mieszk. (D)

    # 3. Demografia i warunki mieszkaniowe
    "X9_saldo_migracji": 453193,        # Saldo migracji na 1000 ludności (S)
    "X10_przyrost_naturalny": 450551,   # Przyrost naturalny na 1000 ludności (S)
    "X11_mieszkania_oddane": 747060,    # Mieszkania oddane do użytkowania na 1000 ludności (S)
    "X12_powierzchnia_mieszkan": 59337, # Przeciętna powierzchnia użytkowa 1 mieszkania [m2] (S)

    # 4. Finanse samorządowe, infrastruktura i środowisko
    "X13_dochody_wlasne_raw": 76070,    # Dochody własne razem [zł] -> przeliczymy na 1 mieszk. (S)
    "X14_wydatki_majatkowe_raw": 634132,# Wydatki majątkowe ogółem [zł] -> przeliczymy na 1 mieszk. (S)
    "X15_kanalizacja": 454056,          # Zmiana udziału korzystających z kanalizacji [pp] (S)
    "X16_lesistosc": 194828,            # Lesistość [%] (S)

    # Zmienna pomocnicza
    "LUDNOSC_ogolem": 72305,            # Ludność ogółem wg stanu na 31 XII
}

YEARS = [2020, 2021, 2022, 2023, 2024]


def fetch_variable_powiaty(var_id: int, var_name: str, years: list[int]) -> pd.DataFrame:
    """Pobiera dane dla wszystkich 380 powiatów (unit-level=5) dla jednej zmiennej."""
    records = []
    page = 0

    while True:
        params = [
            ("unit-level", 5),
            ("page-size", 100),
            ("page", page),
            ("format", "json"),
        ] + [("year", y) for y in years]

        resp = requests.get(
            f"{BASE_URL}/data/by-variable/{var_id}",
            params=params,
            headers=HEADERS,
            timeout=30,
        )

        if resp.status_code == 429:
            print("  [Limit 429 - czekam 20s...]")
            time.sleep(20)
            continue
        if resp.status_code != 200:
            print(f"  [Ostrzeżenie: HTTP {resp.status_code} dla {var_name} (ID={var_id}) - przerywam tę zmienną]")
            return pd.DataFrame()

        payload = resp.json()
        results = payload.get("results", [])
        if not results:
            break

        for unit in results:
            bdl_id = str(unit["id"])
            teryt_4 = bdl_id[2:4] + bdl_id[7:9]
            for val_entry in unit.get("values", []):
                records.append({
                    "teryt": teryt_4,
                    "nazwa_gus": unit["name"],
                    "rok": int(val_entry["year"]),
                    var_name: val_entry.get("val"),
                })

        if len(results) < 100:
            break
        page += 1
        time.sleep(2.0)

    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records).drop_duplicates(subset=["teryt", "rok"])


def build_dataset_incremental(output_path: str = "data/raw/gus_powiaty.csv"):
    out_file = Path(output_path)
    if out_file.exists():
        base_df = pd.read_csv(out_file, dtype={"teryt": str})
        base_df["teryt"] = base_df["teryt"].str.zfill(4)
        existing_cols = set(base_df.columns)
        print(f"Wczytano istniejący plik ({len(base_df)} wierszy). Już pobrane kolumny: {sorted(existing_cols - {'teryt', 'nazwa_gus', 'rok'})}\n")
    else:
        base_df = None
        existing_cols = set()

    # Filtrujemy tylko te zmienne, których jeszcze nie ma w pliku
    missing_vars = {}
    for code, vid in ALL_VARIABLES.items():
        final_code = code.replace("_raw", "")
        if code not in existing_cols and final_code not in existing_cols:
            missing_vars[code] = vid

    print(f"Pozostało do pobrania: {len(missing_vars)} zmiennych.\n")

    for code, vid in missing_vars.items():
        print(f"-> Pobieram {code} (ID: {vid})...")
        df_var = fetch_variable_powiaty(vid, code, YEARS)

        if df_var.empty:
            print(f"   [Nie udało się pobrać {code} — spróbuj ponownie po wygaśnięciu blokady WAF]")
            break  # przerywamy od razu po pierwszym 500, żeby nie nabijać dalszej blokady

        non_null_2023 = df_var[df_var["rok"] == 2023][code].notna().sum()
        print(f"   Pobrano {len(df_var)} rekordów (pokrycie 2023: {non_null_2023} powiatów).")

        if base_df is None:
            base_df = df_var
        else:
            base_df = base_df.merge(df_var[["teryt", "rok", code]], on=["teryt", "rok"], how="outer")

        # Zapis po każdej pobranej zmiennej (bezpieczny checkpoint!)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        base_df.to_csv(out_file, index=False, encoding="utf-8-sig")
        time.sleep(3.5)

    # Przeliczenia per capita, gdy mamy już LUDNOSC_ogolem
    if base_df is not None and "LUDNOSC_ogolem" in base_df.columns:
        if "X8_regon_wykreslone_raw" in base_df.columns:
            base_df["X8_regon_wykreslone"] = (base_df["X8_regon_wykreslone_raw"] / base_df["LUDNOSC_ogolem"] * 10000).round(2)
            base_df.drop(columns=["X8_regon_wykreslone_raw"], inplace=True)

        if "X13_dochody_wlasne_raw" in base_df.columns:
            base_df["X13_dochody_wlasne"] = (base_df["X13_dochody_wlasne_raw"] / base_df["LUDNOSC_ogolem"]).round(2)
            base_df.drop(columns=["X13_dochody_wlasne_raw"], inplace=True)

        if "X14_wydatki_majatkowe_raw" in base_df.columns:
            base_df["X14_wydatki_majatkowe"] = (base_df["X14_wydatki_majatkowe_raw"] / base_df["LUDNOSC_ogolem"]).round(2)
            base_df.drop(columns=["X14_wydatki_majatkowe_raw"], inplace=True)

        base_df.to_csv(out_file, index=False, encoding="utf-8-sig")

    if base_df is not None:
        print(f"\nStan pliku {output_path}: {base_df.shape[0]} wierszy x {base_df.shape[1]} kolumn.")
        print("Kolumny:", list(base_df.columns))


if __name__ == "__main__":
    build_dataset_incremental()