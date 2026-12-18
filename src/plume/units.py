##### BUH, holy project architecture cuz

KG_PER_LB = 0.45359237
KG_PER_SHORT_TON = 907.18474
KG_PER_TONNE = 1000.0
SECONDS_PER_HOUR = 3600.0
SECONDS_PER_YEAR = 365 * 24 * 3600.0
MOLAR_MASS_NO2 = 46.0055e-3


def lb_to_kg(lb):
    return lb * KG_PER_LB


def kg_to_lb(kg):
    return kg / KG_PER_LB


def short_tons_to_kg(tons):
    return tons * KG_PER_SHORT_TON


def kg_to_short_tons(kg):
    return kg / KG_PER_SHORT_TON


def tonnes_per_year_to_kg_per_s(t_per_year):
    return t_per_year * KG_PER_TONNE / SECONDS_PER_YEAR


def kg_per_s_to_tonnes_per_year(kg_per_s):
    return kg_per_s * SECONDS_PER_YEAR / KG_PER_TONNE


def kg_per_s_to_kg_per_h(kg_per_s):
    return kg_per_s * SECONDS_PER_HOUR


def kg_per_h_to_kg_per_s(kg_per_h):
    return kg_per_h / SECONDS_PER_HOUR


def no2_mol_to_kg(mol):
    return mol * MOLAR_MASS_NO2


def no2_kg_to_mol(kg):
    return kg / MOLAR_MASS_NO2
