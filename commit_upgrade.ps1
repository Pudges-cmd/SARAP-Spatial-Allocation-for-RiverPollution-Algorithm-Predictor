#!/usr/bin/env pwsh
# commit_upgrade.ps1 -- Run after notebook executes successfully
cd C:\Users\beris\SARAP
git add SARAP_real_data.ipynb outputs_real/ data/osm_layers.gpkg
git status
git commit -m "Add SARAP_real_data.ipynb: real-data benchmark (RF/XGBoost/CatBoost, LOSO + temporal + permutation)"
git push -u origin upgrade
