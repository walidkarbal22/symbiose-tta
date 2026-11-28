# SYMBIOSE-TTA V4 — Vision 2.0

**Datathon Data-Territoires 2026 | prototype 4 decembre 2026**

**Application hébergée : https://symbiose-tta.streamlit.app/** (mode PRÉCALCULÉ, voir ci-dessous)

Intégration HCP (Data-Territoires) : croisement des parcelles avec les **statistiques officielles du Haut-Commissariat au Plan** — cartographie de la pauvreté multidimensionnelle (mai 2025, échelle communale, RGPH 2014/2024), jointure spatiale documentée (presets) **et dynamique en temps réel** pour toute parcelle dessinée (limites communales OpenStreetMap, 59/162 communes couvertes, lacunes signalées, jamais devinées — voir `data/hcp/README.md`). Couche de **contexte territorial**, jamais une feature du modèle.

Version cumulée : **Task 1** (carte carbone 300 m), **Task 2** (suivi NDVI Sentinel-2 2019/2024), **Task 3** (parcelles de démonstration, secours hors connexion, rapports, graphiques), **Task 4 / Vision 2.0** (intervalle d'incertitude calibré, carte de changement 2019-2024, scénarios économiques, modules d'aide à la décision). Le modèle XGBoost V4 (700 arbres), les 30 variables et les métadonnées de validation ont été conservés sans modification.

## Application hébergée (Streamlit Community Cloud)

L'application est déployée gratuitement sur **https://symbiose-tta.streamlit.app/**. Sur cette instance, les identifiants Earth Engine ne sont pas configurés : l'application fonctionne en **mode PRÉCALCULÉ** et le bandeau correspondant est affiché en permanence. Les analyses des parcelles de démonstration y sont servies depuis le **cache de réponses GEE réelles** (`.live_cache/`, extractions authentiques du 28/11/2026 vers 00:03 UTC : Talassemtane 38,70 t C/ha, Bab Berred 6,84 t C/ha, Derdara 14,61 t C/ha). Aucun nombre n'y est présenté comme une nouvelle acquisition satellite. Pour des analyses GEE **en direct**, lancer l'application en local avec les identifiants du projet (section Installation).

## Aperçu (instance hébergée, mode PRÉCALCULÉ)

![Tableau de bord](docs/screenshot-dashboard.png)

![Résultats de la parcelle Talassemtane](docs/screenshot-results.png)

![Carte thermique carbone](docs/screenshot-heatmap.png)

## Fonctionnement du mode jury

1. Dans **Parcelle sur la carte**, choisir **Talassemtane**, **Bab Berred** ou **Vallée de Derdara**, puis **Charger cette parcelle**.
2. **Si GEE fonctionne :** lancer les boutons d'analyse carbone et NDVI normalement. Toute réponse GEE réussie est enregistrée dans `.live_cache/` et attachée à la géométrie exacte, à la version du modèle, au type d'analyse et au seuil NDVI. La valeur reste une estimation exploratoire.
3. **Si GEE est indisponible mais une vraie réponse a déjà été mise en cache :** cliquer **Charger le cache GEE existant (sans connexion)** ou lancer l'analyse et laisser le repli automatique sur cache. La date d'enregistrement est visible. Un cache peut être obsolète et n'est pas une nouvelle acquisition satellite.
4. **Si aucune extraction authentique n'a été obtenue :** cocher explicitement **Autoriser simulation SYNTHÉTIQUE hors connexion** puis **Charger la simulation instantanée (2 analyses)**. Les données incluses dans `demo_fixtures/` sont des **fictions pédagogiques**, et l'interface ainsi que les rapports affichent « SIMULATION SYNTHÉTIQUE ». **NE PAS présenter ces nombres comme des résultats de télédétection réels.**
5. Télécharger les **CSV bilan**, **CSV pixels** et **rapport PDF** depuis la parcelle analysée ; les résultats simulés ou mis en cache restent étiquetés.
6. Ouvrir **Jury Pack & Graphiques** pour obtenir une comparaison V2→V4 et les 12 variables importantes par gain XGBoost, exportables en PNG.

### Presets de démonstration

| Clé | Centre approximatif | Présentation |
|---|---|---|
| `talassemtane` | 35.1350, -5.13835 | Secteur forestier illustratif proche de Talassemtane |
| `bab_berred` | 34.9833, -4.91667 | Secteur montagnard illustratif près de Bab Berred |
| `derdara` | 35.1213, -5.2903 | Vallée rurale près de Derdara, présentée comme secteur agricole illustratif |

Chaque géométrie est un simple **rectangle de ~445 ha** à l'intérieur de la zone d'étude. Ce **ne sont PAS** des délimitations administratives, forestières ou cadastrales. La vocation agricole du rectangle de Derdara doit être vérifiée visuellement sur l'imagerie ou sur le terrain. Références de localisation : [Talassemtane, maison forestière (35.135031, -5.138350)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11904824/) ; [Bab Berred (34.9833, -4.91667)](https://fr.db-city.com/Maroc--Tanger-T%C3%A9touan-Al-Hoce%C3%AFma--Chefchaouen--Bab-Berred) ; [station Oued Laou Derdara, cours moyen](https://www.israbat.ac.ma/wp-content/uploads/2015/02/05%20El%20Haissoufi%20et%20al%20mep%20final%20080310.pdf).

## Installation Windows 10 / Python 3.12

Ouvrir PowerShell à la racine du dossier extrait :

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Authentifier Earth Engine **pour les analyses réelles uniquement** :

```powershell
python -c "import ee; ee.Authenticate(); ee.Initialize(project='symbiose-tta'); print('GEE OK')"
```

Le projet GEE doit être valide et autorisé pour votre compte ; si l'identifiant diffère, renseigner `SYMBIOSE_GEE_PROJECT` avant de démarrer l'API. Deux terminaux séparés :

```powershell
python -m uvicorn api:app --reload --port 8000
```

```powershell
python -m streamlit run app.py
```

Test de connexion : `http://127.0.0.1:8000/health` et `http://127.0.0.1:8000/gee/health`. **L'utilisation de la simulation synthétique ne nécessite aucune connexion GEE**, mais l'interface Streamlit et FastAPI doivent être lancées pour utiliser tous les boutons de l'application. Dans le cas où FastAPI ne démarre pas du tout, le mode synthétique instantané de Streamlit reste accessible si Streamlit est lancé.

## Contenu du projet

| Fichier/dossier | Usage |
|---|---|
| `api.py`, `app.py` | Backend existant et UI cumulée Tasks 1+2+3 |
| `carbon_heatmap.py`, `vegetation_monitor.py` | Logique conservée des Tasks 1+2 |
| `uncertainty.py`, `uncertainty_calibration_v4.json` | Intervalle P10-P90 calibré (couverture validée 82,48 %, IC95 80,4-84,3 %, domaine Rif) et badge de fiabilité |
| `change_detection.py` | Carte de changement NDVI 2019-2024 (classes improved/degraded/stable/no_data, surfaces indicatives) |
| `economic_scenarios.py` | Scénarios restauration / conservation / agroforesterie, variantes conservateur-central-optimiste, registre de paramètres |
| `carbon_evolution.py`, `reforestation.py`, `fire_risk.py`, `mrv.py`, `marketplace.py`, `digital_twin.py`, `data_sources.py` | Modules Vision 2.0 d'aide à la décision (projections indicatives, non certifiées) |
| `demo_support.py` | Presets, cache authentique sur disque, simulation volontaire, provenance |
| `demo_fixtures/*.json` | 3 couples de résultats **synthétiques**, prêts hors connexion |
| `report_export.py` | Exports CSV UTF-8 et PDF A4 français, mentions scientifiques |
| `pitch_charts.py` | Progression spatiale V2→V4 et gain réel du modèle XGBoost V4 |
| `jury_assets/` | 2 PNG prêts pour le pitch + exemple **synthétique** PDF/CSV |
| `scripts/build_demo_fixtures.py` | Regénère les exemples synthétiques avec le modèle V4 et des features hypothétiques |
| `data/hcp/` | Données officielles HCP : pauvreté multidimensionnelle par commune (2014/2024), fichier brut + CSV extrait + mapping parcelles↔communes documenté |
| `hcp_context.py` | Contexte socio-territorial HCP des parcelles (label `STATISTIQUE OFFICIELLE HCP`), jointure dynamique parcelle↔communes |
| `scripts/fetch_osm_commune_boundaries*.py` | Collecte reproductible des limites communales OpenStreetMap (Nominatim, ODbL) |
| `scripts/extract_hcp_poverty.py` | Extraction reproductible du classeur HCP officiel vers CSV |
| `tests/` | Tests de régression Tasks 1-4 (61 tests) |
| `symbiose_xgb_model_v4.json`, `model_metadata_v4.json` | Modèle V4 (30 variables) et métadonnées utilisés par l'API |
| `symbiose_xgb_model_v3.json`, `model_metadata_v3.json` | Fichiers V3 originaux conservés (comparaison) |

Le dossier `.live_cache` est généré après la première réponse GEE réelle ; il n'est **pas** inclus dans le ZIP. Le cache est lié à l'empreinte de la géométrie exacte, la version du modèle et le seuil NDVI. Il conserve les prédictions et **ne contient pas** de jetons d'authentification. La présence d'un cache ne garantit ni fraîcheur ni représentativité scientifique.

## Vérification et limites

```powershell
python -m pip install pytest
python -m pytest tests -q
```

Tests effectués dans l'environnement de préparation : **61 tests passés** (logique pure Python, formats, source des chiffres, exports, incertitude, scénarios, carte de changement). Un PDF A4 d'exemple a aussi été rendu et inspecté. Depuis, les **tests live GEE des 3 presets ont réussi** (28/11/2026 vers 00:03 UTC : Talassemtane 38,70 t C/ha, Bab Berred 6,84, Derdara 14,61, réponses HTTP 200 enregistrées dans le cache) et un **lancement Streamlit de bout en bout a été vérifié** sur l'instance hébergée (analyse servie depuis le cache étiqueté PRÉCALCULÉ). Avant le 4 décembre, refaire ces vérifications depuis le PC du projet si une démonstration live GEE est prévue.

### Intégrité scientifique pendant le pitch

- Le modèle XGBoost V4 apprend sur la **cible NASA GEDI L4B V2 (2019-04 à 2021-08)** avec des covariables satellitaires 2023 ; les stocks estimés ne sont **pas** des inventaires forestiers terrain vérifiés.
- La conversion `t C × 44/12` est un **équivalent stoechiométrique** et ne prouve **aucun crédit carbone certifié**.
- `P10–P90` (cartes Tasks 1-3) quantifie la variation entre pixels ; ce n'est **pas un intervalle de confiance**.
- L'intervalle d'incertitude de la Task 4 est **calibré** : couverture indépendante validée par nested spatial block CV à **82,48 % (IC95 80,4-84,3 %)**, variante à largeur proportionnelle à la densité prédite, valable dans le **domaine Rif** uniquement ; ce n'est pas une garantie à l'échelle d'une parcelle isolée.
- Le suivi NDVI 2019/2024 est **un indicateur exploratoire**. Une variation d'indice ne démontre ni déforestation, ni reboisement, ni évolution du stock de carbone.
- Le R² V1 = **0,2366** provenait d'un split **aléatoire**. V2 = **0,4433**, V3 = **0,4554** et V4 = **0,7152** sont comparables sous **5-fold Spatial Block CV**. Le gain V3 → V4 (`+0,2598 R²`) vient surtout du changement de cible (WCMC 2010 → NASA GEDI L4B), pas uniquement du modèle.
- Le graphique d'importance est **le gain des splits XGBoost**, calculé sur le vrai modèle V4. **Ce n'est pas du SHAP**, et l'importance ne démontre aucune causalité.
- Les **presets** décrivent des lieux approximatifs ; les **fixtures synthétiques** ne sont pas des données réelles. Les labels dans l'interface et les exports sont obligatoires.

## Checklist d'avant-pitch

- Ouvrir les 3 presets et tester **les deux boutons réels GEE** sur le PC avec les bons credentials (déjà validé le 28/11 côté préparation ; refaire sur le PC du projet si démo live prévue). Sinon, présenter l'instance hébergée en mode PRÉCALCULÉ.
- Valider les nuages, le nombre de pixels exploitables, et l'existence de heatmap/NDVI layer.
- Vérifier que `Charger le cache GEE existant` affiche bien la date de la réponse réellement extraite.
- Tester une exécution synthétique instantanée **avec le panneau explicitement activé** ; vérifier le bandeau « SIMULATION SYNTHÉTIQUE ».
- Télécharger chaque CSV et ouvrir un PDF; comparer les métriques à l'interface.
- Ouvrir les deux PNG `jury_assets/` sur le PC de présentation, sans dépendre d'un réseau.
