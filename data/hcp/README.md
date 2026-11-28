# Données HCP — SYMBIOSE-TTA

## Source officielle

- **Publication :** Haut-Commissariat au Plan (HCP), Direction régionale Tanger-Tétouan-Al Hoceïma — *Cartographie de la pauvreté multidimensionnelle : paysage territorial et dynamique*, **Mai 2025**.
- **Page officielle :** https://www.hcp.ma/region-tanger/Cartographie-de-la-pauvrete-multidimensionnelle-paysage-territorial-et-dynamique-Mai-2025_a713.html
- **Fichier téléchargé :** https://www.hcp.ma/region-tanger/attachment/2748121/ — « BASE DE DONNÉES DE LA CARTOGRAPHIE DE LA PAUVRETÉ MULTIDIMENSIONNELLE » (classeur Excel, dernière sauvegarde 22/05/2025).
- **SHA-256 du fichier brut :** `25f99b881e4ba3a74f7b54e853916c27c023f6ce5229e36e5b60c004fb960311` (`raw/hcp_cartographie_pauvrete_multidimensionnelle_mai2025.xls`)
- **Unité géographique :** commune (niveaux cercle et province aussi conservés).
- **Années de référence :** 2014 et 2024 (RGPH).
- **Téléchargé le :** 28 novembre 2026.

## Variables extraites (`processed/hcp_communes_2014_2024.csv`)

| Colonne | Définition |
|---|---|
| `mpi` | Indice de pauvreté multidimensionnelle (0–1) |
| `poverty_rate_pct` | Taux de pauvreté multidimensionnelle (% population) |
| `intensity_pct` | Intensité de la pauvreté A (% moyen de privations) |
| `vulnerability_rate_pct` | Taux de vulnérabilité à la pauvreté (% population) |
| `health_contribution` / `education_contribution` / `living_conditions_contribution` | Contribution de chaque dimension au MPI (%) |

Contrôle de cohérence : `mpi ≈ (poverty_rate_pct/100) × (intensity_pct/100)` (vérifié dans `tests/test_hcp_integration.py`).

## Méthode de croisement parcelle ↔ commune

Voir `commune_mapping.json` : jointure spatiale des rectangles **indicatifs** des parcelles (pas des limites officielles de sites) avec les polygones communaux **OpenStreetMap** (Nominatim, admin_level=8, requêtés le 28/11/2026). La part de recouvrement (`overlap_pct`) est affichée ; aucune moyenne pondérée n'est calculée : chaque commune concernée est présentée séparément, avec tous ses indicateurs HCP.

## Règles d'honnêteté

- Ces indicateurs sont des **statistiques officielles HCP à l'échelle communale** (label : `STATISTIQUE OFFICIELLE HCP`).
- Ils décrivent le **contexte socio-territorial des communes**, jamais la pauvreté par pixel, par forêt ou des propriétaires de la parcelle.
- Ils ne sont **pas** des features du modèle XGBoost V4.

## Régénération

```bash
pip install xlrd
python scripts/extract_hcp_poverty.py
```
