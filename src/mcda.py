import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from scipy.stats import spearmanr, kendalltau


@dataclass
class VariableMeta:
    code: str
    name: str
    category: str
    var_type: str  # "S" = stymulanta, "D" = destymulanta


# Konfiguracja 16 wskaźników diagnostycznych (4 kategorie x 4 zmienne)
DEFAULT_VARIABLES_META: list[VariableMeta] = [
    # 1. Rynek pracy i kapitał ludzki
# 1. Rynek pracy i kapitał ludzki
    VariableMeta("X1_bezrobocie", "Stopa bezrobocia rejestrowanego [%]", "Rynek pracy", "D"),
    VariableMeta("X2_wynagrodzenie", "Przeciętne wynagrodzenie brutto (Polska=100) [%]", "Rynek pracy", "S"),
    VariableMeta("X3_dlugotrwale_bezrob", "Bezrobotni długotrwale w % bezrobotnych ogółem [%]", "Rynek pracy", "D"),
    VariableMeta("X4_udzial_bezrobotnych", "Bezrobotni w ludności w wieku prod. [%]", "Rynek pracy", "D"),

    # 2. Przedsiębiorczość i rozwój gospodarczy
    VariableMeta("X5_regon_ogolem", "Podmioty REGON na 10 tys. ludności", "Gospodarka", "S"),
    VariableMeta("X6_regon_nowe", "Nowo zarejestrowane podmioty na 10 tys. ludności", "Gospodarka", "S"),
    VariableMeta("X7_inwestycje_przeds", "Nakłady inwestycyjne przedsiębiorstw na 1 mieszk. [zł]", "Gospodarka", "S"),
    VariableMeta("X8_regon_wykreslone", "Podmioty wykreślone z REGON na 10 tys. ludności", "Gospodarka", "D"),
    
    # 3. Demografia i warunki mieszkaniowe
    VariableMeta("X9_saldo_migracji", "Saldo migracji na 1000 ludności", "Demografia i mieszkania", "S"),
    VariableMeta("X10_przyrost_naturalny", "Przyrost naturalny na 1000 ludności", "Demografia i mieszkania", "S"),
    VariableMeta("X11_mieszkania_oddane", "Mieszkania oddane do użytkowania na 1000 ludności", "Demografia i mieszkania", "S"),
    VariableMeta("X12_powierzchnia_mieszkan", "Przeciętna powierzchnia użytkowa 1 mieszkania [m2]", "Demografia i mieszkania", "S"),

    # 4. Finanse samorządowe, infrastruktura i środowisko
    VariableMeta("X13_dochody_wlasne", "Dochody własne budżetów na 1 mieszk. [zł]", "Infrastruktura i finanse", "S"),
    VariableMeta("X14_wydatki_majatkowe", "Wydatki majątkowe inwestycyjne na 1 mieszk. [zł]", "Infrastruktura i finanse", "S"),
    VariableMeta("X15_kanalizacja", "Korzystający z sieci kanalizacyjnej [%]", "Infrastruktura i finanse", "S"),
    VariableMeta("X16_lesistosc", "Lesistość [%]", "Infrastruktura i finanse", "S"),
]


@dataclass
class MCDAResult:
    ranking_df: pd.DataFrame
    active_variables: list[str]
    dropped_low_cv: dict[str, float] = field(default_factory=dict)
    dropped_high_corr: list[tuple[str, str, float]] = field(default_factory=list)
    weights_used: dict[str, float] = field(default_factory=dict)
    spearman_rho: float = 0.0
    kendall_tau: float = 0.0


def preprocess_and_screen(
    df: pd.DataFrame,
    meta_list: list[VariableMeta],
    cv_threshold: float = 0.10,
    corr_threshold: float = 0.85,
    auto_screen: bool = True,
) -> tuple[pd.DataFrame, list[VariableMeta], dict[str, float], list[tuple[str, str, float]]]:
    """
    1. Imputuje ewentualne braki danych medianą.
    2. Opcjonalnie eliminuje zmienne quasi-stałe (V_j <= cv_threshold)
       oraz silnie skorelowane (|r| > corr_threshold).
    """
    data = df.copy()
    available_meta = [m for m in meta_list if m.code in data.columns]

    # Imputacja braków medianą
    for m in available_meta:
        if data[m.code].isna().any():
            data[m.code] = data[m.code].fillna(data[m.code].median())

    dropped_cv: dict[str, float] = {}
    dropped_corr: list[tuple[str, str, float]] = []

    if not auto_screen:
        return data, available_meta, dropped_cv, dropped_corr

    # Etap A: Eliminacja zmiennych quasi-stałych (współczynnik zmienności V_j)
    screened_meta: list[VariableMeta] = []
    for m in available_meta:
        col = data[m.code]
        mean_val = col.mean()
        std_val = col.std(ddof=1)
        # Dla zmiennych mogących przyjmować wartości ujemne (np. saldo migracji) nie odrzucamy po V_j
        if col.min() >= 0 and abs(mean_val) > 1e-9:
            cv = std_val / abs(mean_val)
            if cv <= cv_threshold:
                dropped_cv[m.code] = round(float(cv), 4)
                continue
        screened_meta.append(m)

    # Etap B: Eliminacja zmiennych silnie skorelowanych (|r| > corr_threshold)
    cols = [m.code for m in screened_meta]
    if len(cols) > 1:
        corr_matrix = data[cols].corr(method="pearson").abs()
        to_drop = set()
        for i in range(len(cols)):
            if cols[i] in to_drop:
                continue
            for j in range(i + 1, len(cols)):
                if cols[j] in to_drop:
                    continue
                r_val = corr_matrix.iloc[i, j]
                if r_val > corr_threshold:
                    to_drop.add(cols[j])
                    dropped_corr.append((cols[i], cols[j], round(float(r_val), 4)))

        screened_meta = [m for m in screened_meta if m.code not in to_drop]

    return data, screened_meta, dropped_cv, dropped_corr


def normalize_matrix(
    data: pd.DataFrame,
    meta_list: list[VariableMeta],
    method: str = "unitarization",
) -> pd.DataFrame:
    """
    Normalizuje macierz decyzji i sprowadza destymulanty do stymulant.
    method:
      - 'unitarization': unitaryzacja zerowana Kukuły -> przedział [0, 1]
      - 'vector': normalizacja wektorowa po uprzedniej zamianie D -> S
    """
    norm_df = pd.DataFrame(index=data.index)

    for m in meta_list:
        x = data[m.code].astype(float)

        if method == "unitarization":
            x_min, x_max = x.min(), x.max()
            denom = x_max - x_min
            if denom < 1e-12:
                norm_df[m.code] = 0.0
            elif m.var_type == "S":
                norm_df[m.code] = (x - x_min) / denom
            else:  # Destymulanta
                norm_df[m.code] = (x_max - x) / denom

        elif method == "vector":
            # Najpierw sprowadzamy destymulanty do stymulant przez przesunięcie/odwrócenie
            if m.var_type == "D":
                x_max = x.max()
                x = (x_max - x) + 1e-6  # zachowanie dodatniości
            vec_norm = np.sqrt((x ** 2).sum())
            norm_df[m.code] = x / vec_norm if vec_norm > 1e-12 else 0.0
        else:
            raise ValueError(f"Nieznana metoda normalizacji: {method}")

    return norm_df


def compute_entropy_weights(norm_df: pd.DataFrame) -> dict[str, float]:
    """Wyznacza obiektywne wagi kryteriów metodą entropii Shannona."""
    m_objects = len(norm_df)
    if m_objects <= 1:
        n_vars = len(norm_df.columns)
        return {col: 1.0 / n_vars for col in norm_df.columns}

    # Przesunięcie o mały epsilon, aby uniknąć log(0)
    shifted = norm_df + 1e-9
    p_ij = shifted.div(shifted.sum(axis=0), axis=1)

    k = 1.0 / np.log(m_objects)
    e_j = -k * (p_ij * np.log(p_ij)).sum(axis=0)
    d_j = 1.0 - e_j  # stopień dywersyfikacji informacji

    if d_j.sum() < 1e-12:
        n_vars = len(norm_df.columns)
        return {col: 1.0 / n_vars for col in norm_df.columns}

    w_j = d_j / d_j.sum()
    return w_j.to_dict()


def calculate_topsis(weighted_matrix: pd.DataFrame) -> np.ndarray:
    """
    Algorytm TOPSIS (Hwang & Yoon):
    Zakłada, że wszystkie zmienne zostały już sprowadzone do stymulant.
    Zwraca współczynnik bliskości względnej C_i w przedziale [0, 1].
    """
    v_plus = weighted_matrix.max(axis=0).values
    v_minus = weighted_matrix.min(axis=0).values

    mat = weighted_matrix.values
    d_plus = np.sqrt(((mat - v_plus) ** 2).sum(axis=1))
    d_minus = np.sqrt(((mat - v_minus) ** 2).sum(axis=1))

    denom = d_plus + d_minus
    c_i = np.where(denom > 1e-12, d_minus / denom, 0.0)
    return c_i


def calculate_hellwig(weighted_matrix: pd.DataFrame) -> np.ndarray:
    """
    Klasyczna metoda wzorca rozwoju Zdzisława Hellwiga (1968):
    1. Wzorzec z_0j = max_i(z_ij)
    2. Odległość euklidesowa d_i0 od wzorca
    3. Odległość krytyczna d_0 = mean(d_i0) + 2 * std(d_i0)
    4. Miara syntetyczna s_i = 1 - d_i0 / d_0
    """
    z_0 = weighted_matrix.max(axis=0).values
    mat = weighted_matrix.values

    d_i0 = np.sqrt(((mat - z_0) ** 2).sum(axis=1))
    d_mean = d_i0.mean()
    d_std = d_i0.std(ddof=1)
    d_0 = d_mean + 2.0 * d_std

    s_i = 1.0 - (d_i0 / d_0) if d_0 > 1e-12 else np.zeros(len(mat))
    return s_i


def run_mcda_pipeline(
    df: pd.DataFrame,
    meta_list: list[VariableMeta] = DEFAULT_VARIABLES_META,
    custom_weights: dict[str, float] | None = None,
    use_entropy_weights: bool = False,
    norm_method: str = "unitarization",
    auto_screen: bool = True,
    cv_threshold: float = 0.10,
    corr_threshold: float = 0.85,
) -> MCDAResult:
    """Główny potok obliczeniowy MCDA uruchamiany z poziomu interfejsu Streamlit."""
    screened_df, active_meta, dropped_cv, dropped_corr = preprocess_and_screen(
        df=df,
        meta_list=meta_list,
        cv_threshold=cv_threshold,
        corr_threshold=corr_threshold,
        auto_screen=auto_screen,
    )

    active_codes = [m.code for m in active_meta]
    norm_df = normalize_matrix(screened_df, active_meta, method=norm_method)

    # Dobór i normalizacja wag (suma wag = 1.0)
    if use_entropy_weights:
        raw_weights = compute_entropy_weights(norm_df)
    elif custom_weights:
        raw_weights = {c: max(0.0, float(custom_weights.get(c, 1.0))) for c in active_codes}
    else:
        raw_weights = {c: 1.0 for c in active_codes}

    w_sum = sum(raw_weights.values())
    if w_sum <= 1e-12:
        weights = {c: 1.0 / len(active_codes) for c in active_codes}
    else:
        weights = {c: raw_weights[c] / w_sum for c in active_codes}

    # Macierz ważona
    weighted_df = norm_df.copy()
    for c in active_codes:
        weighted_df[c] = weighted_df[c] * weights[c]

    # Obliczenie obu miar syntetycznych
    topsis_scores = calculate_topsis(weighted_df)
    hellwig_scores = calculate_hellwig(weighted_df)

    # Złożenie tabeli wynikowej
    id_cols = [c for c in ["teryt", "nazwa", "nazwa_gus", "rok"] if c in screened_df.columns]
    res_df = screened_df[id_cols].copy()
    res_df["TOPSIS_score"] = np.round(topsis_scores, 4)
    res_df["TOPSIS_rank"] = res_df["TOPSIS_score"].rank(ascending=False, method="min").astype(int)

    res_df["Hellwig_score"] = np.round(hellwig_scores, 4)
    res_df["Hellwig_rank"] = res_df["Hellwig_score"].rank(ascending=False, method="min").astype(int)
    res_df["Rank_diff"] = res_df["TOPSIS_rank"] - res_df["Hellwig_rank"]

    # Wyniki cząstkowe dla 4 wymiarów tematycznych (do wykresu radarowego powiatu)
    categories = sorted({m.category for m in active_meta})
    for cat in categories:
        cat_cols = [m.code for m in active_meta if m.category == cat]
        if cat_cols:
            res_df[f"Dim_{cat}"] = np.round(norm_df[cat_cols].mean(axis=1), 4)

    res_df = res_df.sort_values("TOPSIS_rank").reset_index(drop=True)

    # Zgodność rankingów
    rho, _ = spearmanr(res_df["TOPSIS_rank"], res_df["Hellwig_rank"])
    tau, _ = kendalltau(res_df["TOPSIS_rank"], res_df["Hellwig_rank"])

    return MCDAResult(
        ranking_df=res_df,
        active_variables=active_codes,
        dropped_low_cv=dropped_cv,
        dropped_high_corr=dropped_corr,
        weights_used={k: round(v, 4) for k, v in weights.items()},
        spearman_rho=round(float(rho), 4),
        kendall_tau=round(float(tau), 4),
    )