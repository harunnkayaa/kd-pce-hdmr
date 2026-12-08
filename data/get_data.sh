#!/usr/bin/env bash
# Downloads the two cleaned datasets used in the experiments from the
# imodels-data repository (Singh et al., imodels). Only two CSV files are fetched.
set -euo pipefail
cd "$(dirname "$0")"
if [ -f fico.csv ] && [ -f readmission.csv ]; then echo "data already present"; exit 0; fi
rm -rf _imd
git clone -q --depth 1 --filter=blob:none --no-checkout https://github.com/csinva/imodels-data _imd
cd _imd
git checkout HEAD -- data_cleaned/fico.csv data_cleaned/readmission_clean.csv
cd ..
cp _imd/data_cleaned/fico.csv fico.csv
cp _imd/data_cleaned/readmission_clean.csv readmission.csv
rm -rf _imd
echo "done: fico.csv, readmission.csv"
