"""Verified data-source citations used by the app, the API and the PDF report.

GEDI facts checked live in Earth Engine on 27/11/2026: asset LARSE/GEDI/GEDI04_B_002 is
GEDI L4B Gridded Aboveground Biomass Density, Version 2 (system:time_start 2019-04-18,
system:time_end 2021-08-04, 1 km, bands MU/SE/NS/QF in Mg/ha for MU and SE).
"""
GEDI_PRODUCT = "NASA GEDI L4B Gridded Aboveground Biomass Density, Version 2"
GEDI_ASSET = "LARSE/GEDI/GEDI04_B_002"
GEDI_PERIOD = "2019-04-18 à 2021-08-04"
GEDI_DOI = "https://doi.org/10.3334/ORNLDAAC/2056"
GEDI_CITATION = (
    "Dubayah, R.O., Armston, J., Healey, S.P., Yang, Z., Patterson, P.L., Saarela, S., Ståhl, G., Duncanson, L., Kellner, J.R. (2022). "
    "GEDI L4B Gridded Aboveground Biomass Density, Version 2. ORNL DAAC, Oak Ridge, Tennessee, USA. " + GEDI_DOI
)
IPCC_CITATION = (
    "IPCC (2006), Guidelines for National Greenhouse Gas Inventories, Vol. 4 (AFOLU), Chap. 4, Table 4.3 : "
    "fraction de carbone de la biomasse aérienne forestière = 0,47 (valeur par défaut Tier 1)."
)

GEDI_METHOD_LINES = [
    f"Produit : {GEDI_PRODUCT} (asset Earth Engine {GEDI_ASSET}), période {GEDI_PERIOD}.",
    "Bande utilisée : MU (densité moyenne de biomasse aérienne, AGBD) en Mg/ha, résolution native 1 km. "
    "Filtres : QF = 2, SE ≤ 15 Mg/ha, NS ≥ 20.",
    "Conversion : AGBC = 0,47 × AGBD, en t C/ha. Le facteur 0,47 est une valeur IPCC Tier 1, non mesurée localement. "
    "CO2e du stock = C × 44/12 (stock, pas séquestration annuelle, pas crédit carbone).",
    "Support spatial : la référence GEDI est à 1 km. La carte à 300 m est une désagrégation par modèle (Sentinel-1/2, SRTM, WorldCover, "
    "Meta 3D), pas une mesure GEDI à 300 m ; sa répartition fine n'est pas validée indépendamment.",
    "Périodes : cible GEDI 2019-2021, covariables Sentinel-1/2 de 2023. Cette différence de période est une limite connue.",
    "La version GEDI L4B V2.1 (DOI 10.3334/ORNLDAAC/2299, jusqu'en mars 2023) n'est pas disponible dans le catalogue Earth Engine et n'est pas utilisée.",
]
