# -*- coding: utf-8 -*-
"""
================================================================================
MONOGRAFÍA HIDROGEOLOGÍA — ORURO
Zonificación de Acuíferos y Evaluación de Vulnerabilidad a la Contaminación
Minera en el Departamento de Oruro mediante Análisis Multicriterio,
Método GOD e Índices Espectrales Sentinel-2

Script: Cálculo de Vulnerabilidad Intrínseca GOD
Método: Foster et al. (1987)

Autor  : Ing. Cristhian Pastor Trujillo Quispe
Inst.  : Universidad Nacional "Siglo XX" (UNSXX)
         Diplomado en Hidrogeología y Recursos Hídricos, 2026

NOTA SOBRE DATOS:
  Los datos de entrada (inventario SIHIBO y cartografía geológica) son
  propiedad de SERGEOMIN y no se distribuyen en este repositorio.
  Para acceso a los datos contactar a SERGEOMIN — Bolivia.

REQUISITOS:
  Python 3.10+, pandas, geopandas, shapely, numpy

ARCHIVOS DE ENTRADA (no incluidos):
  - SIHIBO_Oruro_limpio.csv   : Inventario de pozos SIHIBO, SERGEOMIN 2024
  - Geologia_or.shp           : Cartografía geológica 1:250K, SERGEOMIN 2010
                                 (requiere .shx, .dbf, .prj en la misma carpeta)

ARCHIVOS DE SALIDA:
  - GOD_Oruro.csv             : Tabla de vulnerabilidad por pozo
  - GOD_Oruro.shp             : Shapefile para interpolación IDW en ArcMap
================================================================================
"""

#!/usr/bin/env python3

# ============================================================
# CELDA 0 — MONTAR DRIVE E INSTALAR DEPENDENCIAS (Google Colab)
# ============================================================
# Si ejecutas en Colab, descomenta las líneas siguientes:
# from google.colab import drive
# drive.mount('/content/drive')

# Instalar geopandas si no está disponible
try:
    import geopandas as gpd
    print("geopandas ya disponible ✅")
except ImportError:
    import subprocess
    subprocess.run(['pip', 'install', 'geopandas', '--quiet'], check=True)
    import geopandas as gpd
    print("geopandas instalado ✅")

# ============================================================
# CELDA 1 — IMPORTS Y RUTAS
# ============================================================

import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import numpy as np
import os

print("=" * 58)
print("  VULNERABILIDAD GOD — ORURO")
print("  Foster et al. (1987)")
print("=" * 58)

# ── Rutas base ───────────────────────────────────────────────
# Ajustar DRIVE_BASE según entorno de ejecución:
#   Colab : '/content/drive/MyDrive/Monografia_Oruro'
#   Local : './datos'  (o la carpeta donde estén los archivos)

DRIVE_BASE = './datos'  # <-- modificar según entorno

RUTA_CSV     = os.path.join(DRIVE_BASE, 'SIHIBO_Oruro_limpio.csv')
RUTA_GEO_SHP = os.path.join(DRIVE_BASE, 'Geologia_or.shp')
RUTA_OUT_CSV = os.path.join(DRIVE_BASE, 'GOD_Oruro.csv')
RUTA_OUT_SHP = os.path.join(DRIVE_BASE, 'GOD_Oruro.shp')

# Verificar que los archivos existen antes de continuar
for ruta in [RUTA_CSV, RUTA_GEO_SHP]:
    if os.path.exists(ruta):
        print(f"  ✅ Encontrado: {os.path.basename(ruta)}")
    else:
        print(f"  ❌ NO encontrado: {ruta}")
        print("     → Verificar que el archivo está en la carpeta de datos")

# ============================================================
# CELDA 2 — CARGAR Y LIMPIAR SIHIBO
# ============================================================

df = pd.read_csv(RUTA_CSV, encoding='utf-8-sig')
print(f"\nPozos cargados del SIHIBO: {len(df)}")

# Conversión numérica
cols_numericas = ['ALTURA', 'C_ESTE', 'C_NORTE', 'NIV_EST',
                  'PERF_PROFU', 'CAUD_EXPL', 'HID_TRANSM']
for col in cols_numericas:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
        if col not in ['C_ESTE', 'C_NORTE']:
            df[col] = df[col].replace(0, np.nan)

# Subconjunto GOD: requiere NIV_EST y coordenadas completas
df_god = df[
    df['NIV_EST'].notna() &
    df['C_ESTE'].notna() &
    df['C_NORTE'].notna()
].copy().reset_index(drop=True)

print(f"Pozos con NIV_EST + coordenadas (muestra GOD): {len(df_god)}")
print(f"Pozos excluidos (sin NIV_EST): {len(df) - len(df_god)}")

print(f"\nDistribución TIPO_POZO en muestra GOD:")
print(df_god['TIPO_POZO'].value_counts().to_string())

print(f"\nRango NIV_EST: {df_god['NIV_EST'].min():.1f} – "
      f"{df_god['NIV_EST'].max():.1f} m")
print(f"Pozos surgentes (NIV_EST ≤ 0): "
      f"{(df_god['NIV_EST'] <= 0).sum()}")

# ============================================================
# CELDA 3 — PARÁMETRO G (Groundwater occurrence)
# ============================================================
# En Oruro todos los pozos corresponden a acuífero libre aluvial
# cuaternario → G = 0.6 uniforme (Foster et al., 1987)
# Justificación: no hay evidencia de acuíferos confinados
# significativos en el registro SIHIBO de Oruro

def get_G(tipo_pozo):
    """
    G = tipo de acuífero
    0.0 = confinado/artesiano
    0.4 = semiconfinado
    0.6 = libre (no confinado) — aplica a Oruro
    1.0 = kárstico/fisural expuesto
    """
    # En Oruro: EXCAVADO, PERFORADO, DESCONOCIDO → todos libre
    return 0.6

df_god['G'] = df_god['TIPO_POZO'].apply(get_G)
print(f"\nG asignado — valor único esperado 0.6:")
print(df_god['G'].value_counts().to_string())

# ============================================================
# CELDA 4 — PARÁMETRO D (Depth to water table)
# ============================================================
# NIV_EST en SIHIBO = profundidad al nivel estático en metros
# desde superficie (positivo = bajo superficie, negativo = surgente)

def get_D(niv_est):
    """
    D = profundidad al nivel freático
    Tabla de conversión Foster et al. (1987):
      surgente (≤0m)  → D = 1.0  (máxima vulnerabilidad)
      0–2 m           → D = 0.9
      2–5 m           → D = 0.8
      5–10 m          → D = 0.7
      10–20 m         → D = 0.6
      20–30 m         → D = 0.5
      30–50 m         → D = 0.4
      >50 m           → D = 0.3  (mínima vulnerabilidad)
    """
    if pd.isna(niv_est):
        return 0.5  # valor medio conservador si falta dato

    d = float(niv_est)

    if d <= 0:   return 1.0   # surgente
    if d <= 2:   return 0.9
    if d <= 5:   return 0.8
    if d <= 10:  return 0.7
    if d <= 20:  return 0.6
    if d <= 30:  return 0.5
    if d <= 50:  return 0.4
    return 0.3                 # > 50 m

df_god['D'] = df_god['NIV_EST'].apply(get_D)

print(f"\nEstadísticas D (profundidad freática):")
print(df_god['D'].describe().round(3).to_string())
print(f"\nDistribución D:")
print(df_god['D'].value_counts().sort_index().to_string())

# ============================================================
# CELDA 5 — CARGAR GEOLOGÍA Y VERIFICAR CAMPO PERM
# ============================================================

print("\nCargando shapefile de geología...")
geologia = gpd.read_file(RUTA_GEO_SHP)
print(f"Polígonos geológicos: {len(geologia)}")
print(f"CRS original geología: {geologia.crs}")
print(f"Columnas: {list(geologia.columns)}")

# Verificar campo PERM
if 'PERM' not in geologia.columns:
    raise ValueError(
        "❌ Campo PERM no encontrado en Geologia_or.shp\n"
        f"   Columnas disponibles: {list(geologia.columns)}\n"
        "   Verificar nombre del campo en el shapefile."
    )

print(f"\nValores PERM encontrados:")
print(geologia['PERM'].value_counts().sort_index().to_string())

# Forzar PERM a entero
geologia['PERM'] = pd.to_numeric(geologia['PERM'],
                                  errors='coerce').astype('Int64')

# Reproyectar geología a UTM 19S si es necesario
CRS_UTM19S = 'EPSG:32719'
if str(geologia.crs) != CRS_UTM19S:
    geologia = geologia.to_crs(CRS_UTM19S)
    print(f"Geología reproyectada a UTM 19S ✅")
else:
    print(f"Geología ya en UTM 19S ✅")

# ============================================================
# CELDA 6 — SPATIAL JOIN: ASIGNAR PERM A CADA POZO
# ============================================================

# Construir GeoDataFrame de pozos en UTM 19S
gdf_pozos = gpd.GeoDataFrame(
    df_god,
    geometry=gpd.points_from_xy(df_god['C_ESTE'],
                                 df_god['C_NORTE']),
    crs=CRS_UTM19S
)

print(f"\nEjecutando spatial join (within)...")
print(f"  Pozos entrada: {len(gdf_pozos)}")

# Spatial join: pozo WITHIN polígono geológico
gdf_join = gpd.sjoin(
    gdf_pozos,
    geologia[['PERM', 'geometry']].copy(),
    how='left',
    predicate='within'
)

# Eliminar duplicados por overlapping de polígonos en bordes
# Estrategia: tomar el PERM de mayor valor (más conservador)
n_antes = len(gdf_join)
gdf_join = (gdf_join
            .sort_values('PERM', ascending=False)
            .loc[~gdf_join.index.duplicated(keep='first')])
n_despues = len(gdf_join)

if n_antes != n_despues:
    print(f"  Duplicados por borde eliminados: {n_antes - n_despues} "
          f"(se conservó PERM mayor — criterio conservador)")

# Diagnóstico de cobertura
n_con_perm = gdf_join['PERM'].notna().sum()
n_sin_perm = gdf_join['PERM'].isna().sum()
print(f"  Pozos con PERM asignado: {n_con_perm} "
      f"({n_con_perm/len(gdf_join)*100:.1f}%)")
print(f"  Pozos sin PERM (fuera de cobertura geológica): {n_sin_perm}")

if n_sin_perm > 0:
    print(f"\n  ⚠️  Pozos sin PERM → se asignará O = 0.6 (valor medio)")
    if 'NOM_MUN' in gdf_join.columns:
        print(gdf_join[gdf_join['PERM'].isna()]['NOM_MUN']
              .value_counts().to_string())

# ============================================================
# CELDA 7 — PARÁMETRO O (Overlying lithology)
# ============================================================
# Conversión de PERM (1-5, cartografía 1:250K SERGEOMIN)
# a escala GOD (0.4-0.8)

def get_O_from_PERM(perm):
    """
    O = litología de la zona no saturada
    Tabla de correspondencia para Oruro:
      PERM 1 → Paleozoico (pizarras, cuarcitas) → O = 0.4
      PERM 2 → Mesozoico/Terciario consolidado  → O = 0.5
      PERM 3 → Cretácico/areniscas              → O = 0.6
      PERM 4 → Neógeno sedimentario             → O = 0.7
      PERM 5 → Cuaternario aluvial              → O = 0.8
    """
    if pd.isna(perm):
        return 0.6  # valor medio — pozos fuera de cobertura geológica

    tabla = {1: 0.4, 2: 0.5, 3: 0.6, 4: 0.7, 5: 0.8}
    return tabla.get(int(perm), 0.6)

gdf_join['O'] = gdf_join['PERM'].apply(get_O_from_PERM)

print(f"\nEstadísticas O (litología zona no saturada):")
print(gdf_join['O'].describe().round(3).to_string())
print(f"\nDistribución O:")
print(gdf_join['O'].value_counts().sort_index().to_string())

# ============================================================
# CELDA 8 — CALCULAR ÍNDICE GOD
# ============================================================

gdf_join['GOD'] = gdf_join['G'] * gdf_join['O'] * gdf_join['D']

print(f"\nEstadísticas GOD = G × O × D:")
print(gdf_join['GOD'].describe().round(4).to_string())

# ============================================================
# CELDA 9 — CLASIFICAR VULNERABILIDAD GOD
# ============================================================

def clasificar_GOD(god):
    """
    Clasificación estándar Foster et al. (1987):
      < 0.1         → Insignificante
      0.1 – 0.3     → Bajo
      0.3 – 0.5     → Medio
      ≥ 0.5         → Alto
    Nota: en Oruro con G=0.6 uniforme, GOD máx teórico = 0.6×0.8×1.0 = 0.48
    → la clase 'Alto' (≥0.5) no es alcanzable en este dataset,
      resultado consistente con acuífero libre aluvial no kárstico.
    """
    if pd.isna(god):    return 'Sin dato'
    if god < 0.1:       return '1_Insignificante'
    if god < 0.3:       return '2_Bajo'
    if god < 0.5:       return '3_Medio'
    return                     '4_Alto'

gdf_join['Vulnerabilidad'] = gdf_join['GOD'].apply(clasificar_GOD)

print(f"\nDISTRIBUCIÓN DE VULNERABILIDAD GOD:")
print("=" * 45)
dist = gdf_join['Vulnerabilidad'].value_counts().sort_index()
for clase, n in dist.items():
    pct = n / len(gdf_join) * 100
    barra = '█' * int(pct / 2)
    print(f"  {clase:<20} {n:>4} pozos ({pct:5.1f}%)  {barra}")

# ============================================================
# CELDA 10 — ESTADÍSTICAS POR MUNICIPIO
# ============================================================

if 'NOM_MUN' in gdf_join.columns:
    print(f"\nGOD POR MUNICIPIO (ordenado por GOD medio desc.):")
    print("=" * 65)
    mun_stats = (
        gdf_join.groupby('NOM_MUN')
        .agg(
            N_pozos                  = ('GOD', 'count'),
            GOD_medio                = ('GOD', 'mean'),
            GOD_min                  = ('GOD', 'min'),
            GOD_max                  = ('GOD', 'max'),
            Vulnerabilidad_dominante = ('Vulnerabilidad',
                                        lambda x: x.mode()[0])
        )
        .round(3)
        .sort_values('GOD_medio', ascending=False)
    )
    print(mun_stats.to_string())

# ============================================================
# CELDA 11 — EXPORTAR RESULTADOS
# ============================================================

cols_export = ['CODP', 'NOM_MUN', 'NOMBRE_UH5',
               'C_ESTE', 'C_NORTE', 'ALTURA',
               'NIV_EST', 'TIPO_POZO', 'PERM',
               'G', 'O', 'D', 'GOD', 'Vulnerabilidad']

cols_disponibles = [c for c in cols_export if c in gdf_join.columns]
df_export = gdf_join[cols_disponibles].copy()

# Exportar CSV
df_export.to_csv(RUTA_OUT_CSV, index=False, encoding='utf-8-sig')
print(f"\n✅ CSV exportado: {RUTA_OUT_CSV}")
print(f"   ({len(df_export)} pozos, {len(cols_disponibles)} campos)")

# Exportar Shapefile para ArcMap (IDW directo)
gdf_export = gpd.GeoDataFrame(
    df_export,
    geometry=gpd.points_from_xy(df_export['C_ESTE'], df_export['C_NORTE']),
    crs=CRS_UTM19S
)
gdf_export.to_file(RUTA_OUT_SHP, encoding='utf-8')
print(f"✅ SHP exportado: {RUTA_OUT_SHP}")
print(f"   → Abrir en ArcMap → Spatial Analyst → IDW sobre campo GOD")
print(f"   → Sistema: WGS84 UTM Zona 19S (EPSG:32719)")
print(f"   → Resolución recomendada: 500m (consistente con MCE)")

# ============================================================
# CELDA 12 — RESUMEN EJECUTIVO
# ============================================================

god_vals = gdf_join['GOD']
o_vals   = gdf_join['O']
d_vals   = gdf_join['D']

print(f"\n{'=' * 58}")
print(f"  RESUMEN GOD — RESULTADOS FINALES")
print(f"{'=' * 58}")
print(f"  Método              : GOD (Foster et al., 1987)")
print(f"  Base de datos       : SIHIBO (SERGEOMIN, 2024)")
print(f"  Pozos totales SIHIBO: 416")
print(f"  Pozos analizados    : {len(df_export)} (con NIV_EST)")
print(f"  Cobertura muestra   : {len(df_export)/416*100:.1f}%")
print(f"")
print(f"  Parámetro G : 0.6 uniforme (acuífero libre aluvial)")
print(f"  Parámetro O : {o_vals.min():.1f} – {o_vals.max():.1f} "
      f"(media {o_vals.mean():.3f})")
print(f"  NIV_EST     : {gdf_join['NIV_EST'].min():.1f} – "
      f"{gdf_join['NIV_EST'].max():.1f} m (media {gdf_join['NIV_EST'].mean():.2f} m)")
print(f"  GOD         : {god_vals.min():.3f} – {god_vals.max():.3f} "
      f"(media {god_vals.mean():.3f}, sd {god_vals.std():.3f})")
print(f"  GOD máx teórico: 0.480 (G=0.6, O=0.8, D=1.0)")
print(f"")
print(f"  Distribución final:")
for clase, n in dist.items():
    print(f"    {clase:<20}: {n:>4} pozos ({n/len(gdf_join)*100:.1f}%)")
print(f"{'=' * 58}")
print(f"\n🏁 Script GOD completado sin errores.")
