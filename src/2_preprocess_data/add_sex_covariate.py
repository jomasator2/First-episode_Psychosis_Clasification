"""
add_sex_covariate.py
--------------------
Añade la covariable 'sex' (0=F, 1=M) al dataset de features armonizado con ComBat.

Fuentes de sexo (por prioridad):
  1. p0042024_sex.csv  — cohorte principal
  2. p0012023_sex.csv  — cohorte secundaria (fallback para U/desconocidos)

Formato del ID en df_features_combat.tsv: SUBJECT_SESSION[-control]
  → La parte de sujeto se extrae eliminando el último bloque '_XXXXX[-control]'

Output:
  src/3_classification/data/df_features_combat_sex.tsv
"""

import pandas as pd
from pathlib import Path

# ── Rutas ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]

INPUT_COMBAT   = ROOT / "3_classification/data/df_features_combat.tsv"
CSV_P04        = ROOT / "2_preprocess_data/data/p0042024_sex.csv"
CSV_P01        = ROOT / "2_preprocess_data/data/p0012023_sex.csv"
OUTPUT         = ROOT / "3_classification/data/df_features_combat_sex.tsv"

# ── 1. Cargar combat ───────────────────────────────────────────────────────────
df = pd.read_csv(INPUT_COMBAT, sep="\t")
print(f"Combat cargado: {len(df)} filas, {df.shape[1]} columnas")

# Extraer ID de sujeto (parte antes del último '_', sin sufijo -control)
df["subject"] = (
    df["ID"]
    .str.replace(r"_[^_]+$", "", regex=True)   # elimina _SESSION[-control]
    .str.zfill(6)
)

# ── 2. Construir tabla de sexo (fuente primaria + fallback) ────────────────────
p04 = pd.read_csv(CSV_P04, usecols=["Subject", "M/F"])
p04["Subject"] = p04["Subject"].astype(str).str.zfill(6)
p04 = p04.rename(columns={"M/F": "sex_raw"})

p01 = pd.read_csv(CSV_P01, usecols=["Subject", "M/F"])
p01["Subject"] = p01["Subject"].astype(str).str.zfill(6)
p01 = p01.rename(columns={"M/F": "sex_raw"})

# Combinar: primero p0042024, rellenar desconocidos con p0012023
sex_table = p04.copy()
sex_table.loc[sex_table["sex_raw"] == "U", "sex_raw"] = (
    sex_table.loc[sex_table["sex_raw"] == "U", "Subject"]
    .map(p01.set_index("Subject")["sex_raw"])
)

# Codificar: M → 1, F → 0, U/NaN → NaN
sex_table["sex"] = sex_table["sex_raw"].map({"M": 1, "F": 0, "U": float("nan")})

print(f"\nDistribución de sexo en tabla de referencia:")
print(sex_table["sex_raw"].value_counts().to_string())

# ── 3. Merge con el dataframe combat ──────────────────────────────────────────
sex_lookup = sex_table.set_index("Subject")["sex"]
df["sex"] = df["subject"].map(sex_lookup)

# ── 4. Reporte de cobertura ────────────────────────────────────────────────────
n_known   = df["sex"].notna().sum()
n_unknown = df["sex"].isna().sum()
print(f"\nCobertura en combat ({len(df)} sujetos):")
print(f"  Con sexo conocido : {n_known}  ({n_known/len(df)*100:.1f}%)")
print(f"  Sin sexo (NaN)    : {n_unknown} ({n_unknown/len(df)*100:.1f}%)")
print(f"  Mujeres (sex=0)   : {(df['sex'] == 0).sum()}")
print(f"  Hombres (sex=1)   : {(df['sex'] == 1).sum()}")

if n_unknown > 0:
    print(f"\nSujetos sin sexo asignado:")
    print(df.loc[df["sex"].isna(), ["ID", "subject", "Label"]].to_string(index=False))

# ── 5. Colocar 'sex' justo después de 'Label' y eliminar columna auxiliar ──────
df = df.drop(columns=["subject"])
label_pos = df.columns.get_loc("Label")
cols = list(df.columns)
cols.remove("sex")
cols.insert(label_pos + 1, "sex")
df = df[cols]

# ── 6. Guardar ────────────────────────────────────────────────────────────────
df.to_csv(OUTPUT, sep="\t", index=False)
print(f"\nGuardado: {OUTPUT}")
print(f"Columnas iniciales: ID, Label, sex, [features...]")
