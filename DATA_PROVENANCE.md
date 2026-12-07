# Data provenance and redistribution review

| Input | Source and recorded scope | Release treatment |
|---|---|---|
| eVED | https://bitbucket.org/datarepo/eved-dataset.git ; commit `549403600cf53c749cef57dff40ca8ed0622f2ec`; source archive SHA-256 `4ce320ef96f7a9197e4c2673de70162ab705acf16ff1b2c544ceb2b0bb73d48e` | Raw vehicle traces omitted; verify dataset license and derived model/report rights |
| Chicago TNP | https://data.cityofchicago.org/Transportation/Transportation-Network-Providers-Trips-2023-2024/n26f-ihde ; June 12/13 2024 historical windows; rounded timestamps and published centroids | Raw rows and derived demand cases omitted pending terms review |
| OpenStreetMap | https://www.openstreetmap.org/copyright ; historical Overpass snapshot 2024-06-12T22:00:00Z; Chicago and Ann Arbor bounded networks | © OpenStreetMap contributors; ODbL applies to OSM data; prepared graphs omitted pending derivative-database rights review |
| USGS 3DEP | https://www.usgs.gov/3d-elevation-program ; clipped bare-earth DEMs used for grade | Raw rasters omitted; confirm exact product terms and attribution |
| Legacy UTP graph | Prior unrelated engineering fixture used in four tests | Not included; confirm redistribution rights before adding |

The nominal plant is not measured insertion-level energy. The empirical predictor was trained using measured trip data; the main workload is constructed pooling-compatible demand. Primary numerical outputs and the derived learned model are included for private review. Rights to redistribute all derived artifacts, including candidate catalogs and model parameters, still need author/institutional confirmation. No raw source datasets, historical trip identifiers or graph files are intentionally distributed here. Original source manifests may identify input paths and checksums; these are provenance references, not a copy of the underlying input.

Consult the original documentation and source manifests for quality screens, geographic bounds, query parameters and original output identities. Do not add a broad software license that purports to relicense third-party data.
