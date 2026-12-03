# CS_523_Project_wildfire
A repository that holds the files for Wildfire Severity Prediction from Initial Ignition Conditions using the FPA_FOD_Plus.csv

# Wildfire Severity Prediction from Initial Ignition Conditions (`FPA_FOD_Plus`)

## Purpose

This project is an empirical study that develops a scalable machine-learning pipeline for analyzing and predicting wildfire severity from initial ignition conditions using the `FPA_FOD_Plus` dataset.

1. **Severity Classification:** Wildfire severity classes are derived from final burned area (`FIRE_SIZE`). Because wildfire sizes are heavily skewed, percentile-based thresholds are used rather than arbitrary fixed acreage cutoffs.
2. **Attribute Groups:** Ignition-location attributes are organized into four major domains:
   - **Environmental:** Weather and climate variables.
   - **Biological:** Vegetation and biological characteristics.
   - **Geographic:** Geographic and topographic characteristics.
   - **Human:** Human and infrastructure characteristics.
3. **Ablation & Model Comparison:** Models are trained and evaluated across solo attribute categories as well as progressive cumulative combinations (for example, comparing a weather/climate-only model against models adding topography, vegetation, and infrastructure). This measures the incremental contribution of each data source across different model families rather than relying on a single model's accuracy.

**Key Contribution:** An empirical, large-scale analysis of wildfire severity across broad ignition-attribute categories and multiple models, evaluating both which attribute categories best predict severity and which models perform best for each group configuration.

---

## Dataset & Resource Requirements

- **Source Dataset:** `FPA_FOD_Plus.csv` (~4.67 GB)
- **Original Shape:** `2,302,521` rows × `308` columns
- **Input Path Behavior:** Automatically looks for `FPA_FOD_Plus.csv` in the same directory as the script/notebook; you can update the path constant in **Section 1.2** if the file is stored elsewhere. An auto download of the CSV can be enabled as well.
- **Disk Space:** Ensure at least **20 GB of free disk space** before running, this amount will keep a good buffer of available memory.
   - CSV: ~4.67GB
   - readme: ~10KB
   - wildfire_severity.ipynb: ~2MB
   - requirements: ~400B
   - outputs: ~5-10GB (depends on settings)
- **Runtime:** A full execution can take anywhere from 150 minutes to **over 900 minutes** depending on hardware, code settings, and whether prior checkpoints/models are reused.
   - Current default parameters should make initial run time be around 200 Min with ~16GB RAM and ~14ish cores.

### Ascii file tree before running `wildfire_severity.ipynb`:
```
src
├── readme.md
├── requirements.txt
└── wildfire_severity.ipynb
```
### Ascii file tree after running `wildfire_severity.ipynb`:
```
src
├── outputs
│   ├── checkpoints(parquets)
│   │   ├── cleaned.parquet
│   │   │   └── 1-80 parquets
│   │   ├── raw_fod_plus.parquet
│   │   │   └── 1-80 parquets
│   │   └── features.parquet
│   ├── feature_impoartance
│   │   ├── top_features_by_stage_and_model.csv
│   │   └── top_features_by_stage_and_model.json
│   ├── model_ablation
│   │   ├── detailed_results.json
│   │   └── metrics_summary.csv
│   ├── plots
│   │   ├── high_severity_recall.png
│   │   ├── prog_acc_vs_macro_f1.png
│   │   ├── prog_confusion_matrices_3x3.png
│   │   ├── prog_f1_macro.png
│   │   ├── prog_f1_weighted.png
│   │   ├── solo_confusion_matrices_4x3.png
│   │   └── solo_f1_macro.png
│   ├── previous_settings
│   │   └── prev_clean_RL.json
│   ├── saved_models
│   │   ├── test_01_stage_0_geo_logistic_regression_pipeline.pkl
│   │   ├── test_02_stage_0_geo_decision_tree_pipeline.pkl
│   │   ├── test_03_stage_0_geo_random_forest_pipeline.pkl
│   │   ├── test_04_stage_0_env_logistic_regression_pipeline.pkl
│   │   ├── test_05_stage_0_env_decision_tree_pipeline.pkl
│   │   ├── test_06_stage_0_env_random_forest_pipeline.pkl
│   │   ├── test_07_stage_0_bio_logistic_regression_pipeline.pkl
│   │   ├── test_08_stage_0_bio_decision_tree_pipeline.pkl
│   │   ├── test_09_stage_0_bio_random_forest_pipeline.pkl
│   │   ├── test_10_stage_0_hum_logistic_regression_pipeline.pkl
│   │   ├── test_11_stage_0_hum_decision_tree_pipeline.pkl
│   │   ├── test_12_stage_0_hum_random_forest_pipeline.pkl
│   │   ├── test_13_stage_1_geo_env_logistic_regression_pipeline.pkl
│   │   ├── test_14_stage_1_geo_env_decision_tree_pipeline.pkl
│   │   ├── test_15_stage_1_geo_env_random_forest_pipeline.pkl
│   │   ├── test_16_stage_2_geo_env_bio_logistic_regression_pipeline.pkl
│   │   ├── test_17_stage_2_geo_env_bio_decision_tree_pipeline.pkl
│   │   ├── test_18_stage_2_geo_env_bio_random_forest_pipeline.pkl
│   │   ├── test_19_stage_3_geo_env_bio_hum_logistic_regression_pipeline.pkl
│   │   ├── test_20_stage_3_geo_env_bio_hum_decision_tree_pipeline.pkl
│   │   └── test_21_stage_3_geo_env_bio_hum_random_forest_pipeline.pkl
│   └── wildfire_severity_report.md
├── FPA_FOD_Plus.csv
├── readme.md
├── requirements.txt
└── wildfire_severity.ipynb
```


---

## Required Libraries

There should be a `requirements.txt` file that contains all the recommended environment packages for working with these files, if not, please save the pinned environment packages below to `requirements.txt` and install with `pip install -r requirements.txt`:

```
ipykernel==7.3.0
jupyterlab==4.6.3
numpy==2.5.2
pandas==3.0.5
dask==2026.8.0
pyarrow==25.0.1
matplotlib==3.11.1
seaborn==0.13.2
scikit-learn==1.9.1
joblib==1.6.0
```

---

## Code

The code is designed to be run using the run all button. Running things at random can lead to things not working or imporper saving.

- TODO:
   - make one json file that saves all constants and is used to check what needs to be re-ran.
   - simplify re-run logic.
   - add file deletion controls for all directories.


### Code execution

To execute the code, please have the `wildfire_severity.ipynb` file and `FPA_FOD_Plus.csv` file in the python enviroment in which you have downloaded the requirements.txt file.

Then please change the constants in the `Control constants` section to run the code with the behavior you want. Then simply press run all.

### File structure

0. **Control constants:** This section holds constants that changes the codes behavior.
   - **FORCE_RERUN:** Setting this to true causes the CLEANED_PARQUET and FEATURES_PARQUET to be recreated based on the other constants; it also causes all test/training to be redone
   - **DOWNLOAD_CSV:** Setting this to true will cause the code to download the FOD_FPA_Plus.csv(~4.67GB) to be downloaded. 
   - **PARQUET_COMPRESSION:** Sets what kind of compression to use for parquet creation. (default = "snappy")
   - **INDENT:** Sets what level of indent to use when writing JSON file. (default = 1)
   - **RANDOM_STATE:** sets the random seed used. (default = 42)
   - **MAX_CATEGORIES:** Sets max categories for preproccessor. (default = 25)
   - **RANDOM_FOREST_PARAMETERS:**
      - **RFP_N_ESTIMATORS:** Sets the number of trees in the forest. (default = 100)
      - **RFP_MAX_DEPTH:** Sets the maximum depth of each tree. (default = 15)
      - **RFP_MIN_SAMPLES_LEAF:** Sets the minimum number of samples required to be at a leaf node. (default = 20)
      - **RFP_MAX_SAMPLES:** Sets the fraction or number of samples drawn from the training set to fit each base estimator. (default = 0.30)
      - **RFP_CLASS_WEIGHT:** Sets weights associated with classes for imbalanced data. (default = "balanced")
      - **RFP_N_JOBS:** Sets the number of parallel jobs to run for fitting and predicting. (default = -1
   - **LOGISTIC_REGRESSION_PARAMETERS:**
      - **LRP_SOLVER:** Sets the algorithm used in the optimization problem. (default = "lbfgs")
      - **LRP_MAX_ITER:** Sets the maximum number of iterations taken for the solvers to converge. (default = 250)
      - **LRP_CLASS_WEIGHT:** Sets weights associated with classes for imbalanced data. (default = "balanced")
      - **LRP_TOL:** Sets the tolerance for stopping criteria. (default = 1e-3)
   - **DECISION_TREE_PARAMETERS:**
      - **DTP_MAX_DEPTH:** Sets the maximum depth of the tree. (default = 15)
      - **DTP_MIN_SAMPLE_LEAF:** Sets the minimum number of samples required to be at a leaf node. (default = 50)
      - **DTP_CLASS_WEIGHT:** Sets weights associated with classes for imbalanced data. (default = "balanced")

1. **Initializations:** This sections contains the imports and constant settings used throughout the code.
   - **1.1 Imports:** Holds the imports needed to run the file.
   - **1.2 Paths:** Holds the constants that determine the file path for directory/file reading and creation.
   - **1.3 CSV check and download:** Holds the code that checks if the CSV is available and downloads if its is not and `DOWNLOAD_CSV=True`
   - **1.4 Column constants:** Holds the constants that determines what columns are dropped and how columns are grouped together.
   - **1.5 Test/Training constants:** Holds the constant that determine column group dictionary, what engineered features exist, experiment amount and stages, order of model testing
   - **1.6 Cleaning rules:** Holds the cleaning rules for the dataset, can check ranges, sting length, or any other user implemented function.
      - Format: `"variable_name": {"check_type": "check_type_name", "measure_variables": 2, ... "action": "user_function_for_incorrect_val"}`
   - **1.7 Cleaning rules check:** Holds functions that save and check for changes to the cleaning rules.

2. **Data Cleaning & Parquet Checkpoints (Resumable):**
   - **2.1 User defined range cleaner helper functions:** Holds functions that the user defines for data cleaning.
   - **2.2 Range_and_Format_Cleaner pipeline:** Holds the cleaning pipeline.
      - TODO: make it easier to define and add user functions.
   - **2.3 summary and parquet:** Holds the functions that summarize the cleaning changes made and turn csv into parquet.
   - **2.4 Section 2 Run code:**Holds the code that runs section 2; clean data and create parquets.

3. **Feature Engineering & Severity Target Preparation (Resumable):** Holds the feature engineering pipeline and runs it. Features can be added by adding them to the `# ADD FEATURES HERE` section and can be added to the test by adding the created features to the correct `ENGINEERED_BY_GROUP` constant.
   - **3.1 Feature_Engineer pipeline:** Holds the pipeline code.
      - TODO: make it easier to define and add user features.
   - **3.2 Section 3 Run code:** Holds the code that runs section 3; runs feature pipeline and creates the feature.parquet.

4. **Single-Category Baseline & Progressive Cumulative Model Training (Skip Already Completed):** 
   - **4.1 Helpers:** Holds helper functions for test/training.
   - **4.2 Main functions (split,preprocessor,etc):** Holds the main spliting and preproccessing funtions.
   - **4.3 Section 4 Run code:** Holds the code that starts the training/test.

5. **Visualization & Research Question Report Generation:** Holds the code for creating plots and markdown file
   - **5.1 Data initializations::** reads in the CSV's and json file.
   - **5.2 Plot/Report helper functions:** Holds functions that are used to retrieve data from loaded files for plot creation.
   - **5.3 Plots** Holds functions that create the 7 plots from the data.
   - **5.4 plot run code:** Holds code that runs plot functions
   - **5.5 Markdown report:** Holds the code that creates the markdown report file; the file summarizes the metirc data into tables.


## All variables grouped

### KEY COLUMNS
| Column Name | Data Type | Description | Reference / Notes |
| --- | --- | --- | --- |
| `FIRE_YEAR` | `int` | Calendar year in which the fire was discovered or confirmed to exist | |
| `FIRE_SIZE` | `double` | The estimate of acres within the final perimeter of the fire | |

---

### DROPPED COLUMNS

| Column Name | Data Type | Description | Reference / Notes |
| --- | --- | --- | --- |
| `FOD_ID` | `int` | Unique numeric record identifier | |
| `FPA_ID` | `string` | Unique identifier that contains information necessary to track back to the original record in the source dataset | |
| `SOURCE_SYSTEM_TYPE` | `string` | Type of source database or system that the record was drawn from (federal,nonfederal, or interagency) | |
| `SOURCE_SYSTEM` | `string` | Name of or other identifier for source database or system that the record was drawn from | |
| `NWCG_REPORTING_AGENCY` | `string` | Active National Wildlife Coordinating Group (NWCG) Unit Identifier for the agency preparing the fire report (BIA = Bureau of Indian Affairs, BLM = Bureau of Land Management, BOR = Bureau of Reclamation, DOD = Department of Defense, DOE = Department of Energy, FS = Forest Service, FWS = Fish and Wildlife Service, IA = Interagency Organization, NPS = National Park Service, ST/C&L = State, County, or Local Organization, and TRIBE = Tribal Organization) | |
| `NWCG_REPORTING_UNIT_ID` | `string` | Active NWCG Unit Identifier for the unit preparing the fire report | |
| `NWCG_REPORTING_UNIT_NAME` | `string` | Active NWCG Unit Name for the unit preparing the fire report | |
| `SOURCE_REPORTING_UNIT` | `string` | Code for the agency unit preparing the fire report, based on code/name in the source dataset | |
| `SOURCE_REPORTING_UNIT_NAME` | `string` | Name of reporting agency unit preparing the fire report, based on code/name in the source dataset | |
| `LOCAL_FIRE_REPORT_ID` | `string` | Number or code that uniquely identifies an incident report for a particular reporting unit and a particular calendar year | |
| `LOCAL_INCIDENT_ID` | `string` | Number or code that uniquely identifies an incident for a particular local fire management organization within a particular calendar year | |
| `FIRE_CODE` | `string` | Code used within the interagency wildland fire community to track and compile cost information for emergency fire suppression | https://www.firecode.gov/ |
| `FIRE_NAME` | `string` | Name of the incident, from the fire report (primary) or ICS-209 report (secondary) | |
| `ICS_209_PLUS_INCIDENT_JOIN_ID` | `string` | Primary identifier needed to join into operational situation reporting data for the incident in the ICS-209 PLUS dataset | |
| `ICS_209_PLUS_COMPLEX_JOIN_ID` | `string` | If part of a complex, secondary identifier potentially needed to join to operational situation reporting data for the incident in the ICS-209-PLUS dataset (2014 and later only) | |
| `MTBS_ID` | `string` | Incident identifier, from the MTBS perimeter dataset | |
| `MTBS_FIRE_NAME` | `string` | Name of the incident, from the MTBS perimeter datase | |
| `COMPLEX_NAME` | `string` | Name of the complex under which the fire was ultimately managed, when discernible | |
| `DISCOVERY_DATE` | `timestamp` | Date on which the fire was discovered or confirmed to exist | |
| `DISCOVERY_DOY` | `string` | Day of year on which the fire was discovered or confirmed to exist | |
| `DISCOVERY_TIME` | `string` | Time of day that the fire was discovered or confirmed to exist | |
| `NWCG_CAUSE_AGE_CATEGORY` | `string` | If cause attributed to children (ages 0-12) or adolescents (13-17), the value for this data element is set to Minor; otherwise null | |
| `CONT_DATE` | `string` | Date on which the fire was declared contained or otherwise controlled (mm/dd/yyyy) | |
| `CONT_DOY` | `string` | Day of year on which the fire was declared contained or otherwise controlled | |
| `CONT_TIME` | `double` | Time of day that the fire was declared contained or otherwise controlled (hhmm where hh=hour, mm=minutes | |
| `FIRE_SIZE` | `double` | The estimate of acres within the final perimeter of the fire | |
| `FIRE_SIZE_CLASS` | `string` | code for fire size based on the number of acres within the final fire perimeter (A=greater than 0 but less than or equal to 0.25 acres, B=0.26-9.9 acres, C=10.0-99.9 acres, D=100-299 acres, E=300-999 acres, F=1000-4999, G=5000+ acres) | |
| `FIPS_NAME` | `string` | County name from the FIPS publication 6-4 for representation of counties and equivalent entities, based on the nominal designation in the fire report | |
| `LatLong_State` | `string` | State found at the latitude and longitude | |
| `LatLong_County` | `string` | County found at the latitude and longitude | |
| `NAME` | `string` | Pyrome name | https://www.fs.usda.gov/rds/archive/catalog/RDS-2020-0020 |
| `MOD_NDVI_12m` | `string` | Monthly NDVI in the 12 months prior to fire discovery | https://lpdaac.usgs.gov/products/mod13c2v061/ |
| `MOD_EVI_12m` | `string` | Monthly EVI in the 12 months prior to fire discovery | https://lpdaac.usgs.gov/products/mod13c2v061/ |
| `IALMIL_87` | `double` | Low median household income as a percent of territory median income in 2009 (percentile) | |
| `IAPLHS_88` | `double` | Percentage households below 100% of federal poverty line in 2009 for island areas (percentile) | |
| `IAULHS_89` | `string` | Unemployment (percent) in 2009 for island areas (percentile) | |
| `IAHSEF` | `double` | Percent individuals age 25 or over with less than high school degree in 2009 | |
| `No_FireStation_1km` | `string` | Number of fire stations in a 1 km radius around the fire ignition point | https://hifld-geoplatform.opendata.arcgis.com/datasets/0ccaf0c53b794eb8ac3d3de6afdb3286_0/explore?location=40.454087%2C-120.631622%2C4.30 |
| `road_county_dis` | `double` | Distance from country road (m) | https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html |
| `road_interstate_dis` | `double` | Distance from interstate road (m) | https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html |
| `road_other_dis` | `double` | Distance from other road (m) | https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html |
| `road_state_dis` | `double` | Distance from state road (m) | https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html |
| `road_US_dis` | `double` | Distance from US road (m) | https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html |
| `Evacuation` | `double` | Estimated ground transport time in hours from the fire ignition point to a definitive care facility (hospital) | https://firenet365.sharepoint.com/sites/RiskManagementAssistance/Shared%20Documents/Forms/AllItems.aspx?ga=1&id=%2Fsites%2FRiskManagementAssistance%2FShared%20Documents%2FRMA%20Fires%2F%2BRMA%20Dashboard%20Analytics%2FEstimated%20Ground%20Evacuation%20%28from%20WFDSS%29&viewid=3762ae89%2Dac1f%2D4678%2D9b67%2Ddf3979859dfe |
| `CheatGrass` | `string` | Cheatgrass percent cover | https://www.sciencebase.gov/catalog/item/61716970d34ea36449a77130 |
| `ExoticAnnualGrass` | `string` | Non-native annual grass percent cover | https://www.sciencebase.gov/catalog/item/61716970d34ea36449a77131 |
| `Medusahead` | `double` | Medusahead percent cover | https://www.sciencebase.gov/catalog/item/61716970d34ea36449a77132 |
| `PoaSecunda` | `double` | Poa secunda percent cover | https://www.sciencebase.gov/catalog/item/61716970d34ea36449a77133 |
| `UI_EXP` | `string` | UI_EXP | |
| `THRHLD` | `string` | THRHLD | |
| `geometry` | `string` | Latitude and Longitude projected onto a SRID | |

---

### GEOGRAPHICAL COLUMNS

| Column Name | Data Type | Description | Reference / Notes |
| --- | --- | --- | --- |
| `STATE` | `string` | Two-letter alphabetic code for the state in which the fire burned (or originated), based on the nominal designation in the fire report | |
| `COUNTY` | `string` | County, or equivalent, in which the fire burned (or originated), based on nominal designation in the fire report | |
| `FIPS_CODE` | `string` | Five-digit code from the Federal Information Process Standards (FIPS) publication 6-4 for representation of counties and equivalent entities, based on the nominal designation in the fire report | |
| `TRACT` | `double` | Census Bureau geographic identifier | |
| `LATITUDE` | `string` | Latitude (NAD83) for point location of the fire (decimal degrees) | |
| `LONGITUDE` | `string` | Longitude (NAD83) for point location of the fire (decimal degrees) | |
| `Ecoregion_US_L4CODE` | `string` | Ecoregion level 4 code in the United States | https://www.epa.gov/eco-research/ecoregions-north-america |
| `Ecoregion_US_L3CODE` | `string` | Ecoregion level 3 code in the United States | https://www.epa.gov/eco-research/ecoregions-north-america |
| `Ecoregion_NA_L3CODE` | `string` | Ecoregion level 3 code in the United States, Canada, and Mexico | https://www.epa.gov/eco-research/ecoregions-north-america |
| `Ecoregion_NA_L2CODE` | `string` | Ecoregion level 2 code in the United States, Canada, and Mexico | https://www.epa.gov/eco-research/ecoregions-north-america |
| `Ecoregion_NA_L1CODE` | `string` | Ecoregion level 1 code in the United States, Canada, and Mexico | https://www.epa.gov/eco-research/ecoregions-north-america |
| `GACCAbbrev` | `string` | Geographical Area Coordination Center (GACC) abbreviation | https://gacc.nifc.gov/index.html |
| `GACC_PL` | `string` | GACC Preparedness Level | https://gacc.nifc.gov/index.html |
| `GACC_New_fire` | `string` | Total number of new fires reported in each Geographic Area | https://gacc.nifc.gov/index.html |
| `GACC_New_LF` | `string` | Total number of new large fires that were previously not reported as a large fire in the IMSR report | https://gacc.nifc.gov/index.html |
| `GACC_Uncont_LF` | `string` | Total number of uncontained large fires burning within the geographic area | https://gacc.nifc.gov/index.html |
| `GACC_Type_1_IMTs` | `double` | Number of Type 1 Incident Management Teams assigned within the geographic area | https://gacc.nifc.gov/index.html |
| `GACC_Type_2_IMTs` | `double` | Number of Type 2 Incident Management Teams assigned within the geographic area | https://gacc.nifc.gov/index.html |
| `GACC_NIMO_Teams` | `double` | Number of National Incident Management Organization Teams assigned within the geographic area | https://gacc.nifc.gov/index.html |
| `GACC_Area_Command_Teams` | `double` | Number of Area Command Teams assigned within the geographic area | https://gacc.nifc.gov/index.html |
| `GACC_Fire_Use_Teams` | `double` | Number of Fire Use Teams assigned within the geographic area | https://gacc.nifc.gov/index.html |

---

### ENVIROMENTAL COLUMNS

| Column Name | Data Type | Description | Reference / Notes |
| --- | --- | --- | --- |
| `TRI_1km` | `string` | Average Terrain Ruggedness Index in 1 km radius around the ignition point | https://landfire.gov/topographic.php |
| `TRI` | `double` | Terrain Ruggedness Index | https://landfire.gov/topographic.php |
| `Aspect_1km` | `double` | Average aspect in 1 km radius around the ignition point | https://landfire.gov/topographic.php |
| `Elevation_1km` | `double` | Average elevation in 1 km radius around the ignition point | https://landfire.gov/topographic.php |
| `Elevation` | `double` | Elevation in m | https://landfire.gov/topographic.php |
| `Slope_1km` | `double` | Average slope in 1 km radius around the ignition point | https://landfire.gov/topographic.php |
| `Aspect` | `double` | 0-360 indicating azimuth (0=N, 90=E, 180=S, 270=W) | https://landfire.gov/topographic.php |
| `Slope` | `double` | 0-90 degrees | https://landfire.gov/topographic.php |
| `TPI` | `double` | Topographic Position Index | https://landfire.gov/topographic.php |
| `TPI_1km` | `double` | Average Topographic Position Index in 1 km radius around the ignition point | https://landfire.gov/topographic.php |
| `Land_Cover` | `string` | Land cover at the fire ignition point for the year of the fire, or the closest year prior to ignition for which data are available. NLCD 2019 contains 34 products characterizing land cover and land cover change across 8 periods from 2001-2019. | https://www.mrlc.gov/ |
| `Land_Cover_1km` | `string` | Three dominant land cover types at the fire ignition point n for the year of the fire, or the closest year prior to ignition for which data are available | https://www.mrlc.gov/ |
| `Annual_etr` | `double` | Annual total reference evapotranspiration (mm) | http://thredds.northwestknowledge.net:8080/thredds/catalog/MET/climatologies/catalog.html |
| `Annual_precipitation` | `double` | Annual total precipitation (mm) | http://thredds.northwestknowledge.net:8080/thredds/catalog/MET/climatologies/catalog.html |
| `Annual_tempreture` | `double` | Annual average temperature (k) | http://thredds.northwestknowledge.net:8080/thredds/catalog/MET/climatologies/catalog.html |
| `Aridity_index` | `double` | Ratio of precipitation to reference evapotranspiration (P/PET) | http://thredds.northwestknowledge.net:8080/thredds/catalog/MET/climatologies/catalog.html |
| `pr` | `double` | Precipitation amount (mm) | https://www.climatologylab.org/gridmet.html |
| `tmmn` | `double` | Minimum temperature (K) | https://www.climatologylab.org/gridmet.html |
| `tmmx` | `double` | Maximum temperature (K) | https://www.climatologylab.org/gridmet.html |
| `rmin` | `double` | Minimum relative humidity (%) | https://www.climatologylab.org/gridmet.html |
| `rmax` | `double` | Maximum relative humidity (%) | https://www.climatologylab.org/gridmet.html |
| `sph` | `double` | Specific humidity (kg/kg) | https://www.climatologylab.org/gridmet.html |
| `vs` | `double` | Wind velocity at 10 m above ground (m/s) | https://www.climatologylab.org/gridmet.html |
| `th` | `double` | Wind direction (degrees clockwise from north) | https://www.climatologylab.org/gridmet.html |
| `srad` | `double` | Surface downward shortwave radiation (W/m^2) | https://www.climatologylab.org/gridmet.html |
| `etr` | `double` | Daily reference evapotranspiration (alfalfa, mm) | https://www.climatologylab.org/gridmet.html |
| `fm100` | `double` | 100-hour dead fuel moisture (%) | https://www.climatologylab.org/gridmet.html |
| `fm1000` | `double` | 1000-hour dead fuel moisture (%) | https://www.climatologylab.org/gridmet.html |
| `bi` | `double` | Burning index (NFDRS fire danger index) | https://www.climatologylab.org/gridmet.html |
| `vpd` | `double` | Mean vapor pressure deficit (kPa) | https://www.climatologylab.org/gridmet.html |
| `erc` | `double` | Energy release component (NFDRS fire danger index) | https://www.climatologylab.org/gridmet.html |
| `pr_5D_mean` | `double` | Precipitation average in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `tmmn_5D_mean` | `double` | Minimum temperature average in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `tmmx_5D_mean` | `double` | Maximum temperature average in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `rmin_5D_mean` | `double` | Minimum relative humidity average in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `rmax_5D_mean` | `double` | Maximum relative humidity average in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `sph_5D_mean` | `double` | Specific humidity average in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `vs_5D_mean` | `double` | Wind velocity average in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `th_5D_mean` | `double` | Wind direction average in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `srad_5D_mean` | `double` | Surface downward shortwave radiation average in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `etr_5D_mean` | `double` | Daily reference evapotranspiration average in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `fm100_5D_mean` | `double` | 100-hour dead fuel moisture average in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `fm1000_5D_mean` | `double` | 1000-hour dead fuel moisture average in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `bi_5D_mean` | `double` | Burning index average in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `vpd_5D_mean` | `double` | Vapor pressure deficit average in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `erc_5D_mean` | `double` | Energy release component average in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `pr_5D_min` | `double` | Minimum precipitation in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `pr_5D_max` | `double` | Maximum precipitation in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `tmmn_5D_max` | `double` | Maximum minimum temperature in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `tmmx_5D_max` | `double` | Maximum maximum temperature in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `rmin_5D_min` | `double` | Minimum minimum relative humidity in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `rmax_5D_min` | `double` | Minimum maximum relative humidity in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `sph_5D_min` | `double` | Minimum specific humidity in a 5-day window centered ont the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `vs_5D_max` | `double` | Maximum wind velocity in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `th_5D_max` | `double` | Maximum wind direction in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `srad_5D_max` | `double` | Maximum surface downward shortwave radiation in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `etr_5D_max` | `double` | Maximum daily reference evapotranspiration in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `fm100_5D_min` | `double` | Minimum 100-hour dead fuel moisture in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `fm1000_5D_min` | `double` | Minimum 1000-hour dead fuel moisture in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `bi_5D_max` | `double` | Maximum burning index in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `vpd_5D_max` | `double` | Maximum vapor pressure deficit in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `erc_5D_max` | `double` | Maximum venergy release component in a 5-day window centered on the fire discovery date | https://www.climatologylab.org/gridmet.html |
| `pr_Normal` | `double` | Long term average precipitation | http://thredds.northwestknowledge.net:8080/thredds/catalog/MET/climatologies/catalog.html |
| `tmmn_Normal` | `double` | Long term average minimum temperature | http://thredds.northwestknowledge.net:8080/thredds/catalog/MET/climatologies/catalog.html |
| `tmmx_Normal` | `double` | Long term average maximum temperature | http://thredds.northwestknowledge.net:8080/thredds/catalog/MET/climatologies/catalog.html |
| `rmin_Normal` | `double` | Long term average minimum relative humidity | http://thredds.northwestknowledge.net:8080/thredds/catalog/MET/climatologies/catalog.html |
| `rmax_Normal` | `double` | Long term average maximum relative humidity | http://thredds.northwestknowledge.net:8080/thredds/catalog/MET/climatologies/catalog.html |
| `sph_Normal` | `double` | Long term average specific humidity | http://thredds.northwestknowledge.net:8080/thredds/catalog/MET/climatologies/catalog.html |
| `srad_Normal` | `double` | Long term average surface downward shortwave radiation | http://thredds.northwestknowledge.net:8080/thredds/catalog/MET/climatologies/catalog.html |
| `fm100_Normal` | `double` | Long term average 100-hour dead fuel moisture | http://thredds.northwestknowledge.net:8080/thredds/catalog/MET/climatologies/catalog.html |
| `fm1000_Normal` | `double` | Long term average 1000-hour dead fuel moisture | http://thredds.northwestknowledge.net:8080/thredds/catalog/MET/climatologies/catalog.html |
| `bi_Normal` | `double` | Long term average burning index | http://thredds.northwestknowledge.net:8080/thredds/catalog/MET/climatologies/catalog.html |
| `vpd_Normal` | `double` | Long term average mean vapor pressure deficit | http://thredds.northwestknowledge.net:8080/thredds/catalog/MET/climatologies/catalog.html |
| `erc_Normal` | `double` | Percentile of energy release component | http://thredds.northwestknowledge.net:8080/thredds/catalog/MET/climatologies/catalog.html |
| `tmmn_Percentile` | `string` | Percentile range of minimum temperature | http://thredds.northwestknowledge.net:8080/thredds/catalog/MET/climatologies/catalog.html |
| `tmmx_Percentile` | `string` | Percentile range of maximum temperature | http://thredds.northwestknowledge.net:8080/thredds/catalog/MET/climatologies/catalog.html |
| `sph_Percentile` | `string` | Percentile range of specific humidity | http://thredds.northwestknowledge.net:8080/thredds/catalog/MET/climatologies/catalog.html |
| `vs_Percentile` | `string` | Percentile range of wind velocity | http://thredds.northwestknowledge.net:8080/thredds/catalog/MET/climatologies/catalog.html |
| `fm100_Percentile` | `string` | Percentile range of 100-hour dead fuel moisture | http://thredds.northwestknowledge.net:8080/thredds/catalog/MET/climatologies/catalog.html |
| `bi_Percentile` | `string` | Percentile range of burning index | http://thredds.northwestknowledge.net:8080/thredds/catalog/MET/climatologies/catalog.html |
| `vpd_Percentile` | `string` | Percentile range of vapor pressure deficit | http://thredds.northwestknowledge.net:8080/thredds/catalog/MET/climatologies/catalog.html |
| `erc_Percentile` | `string` | Percentile range of energy release component | http://thredds.northwestknowledge.net:8080/thredds/catalog/MET/climatologies/catalog.html |

---

### BIOLOGICAL COLUMNS 

| Column Name | Data Type | Description | Reference / Notes |
| --- | --- | --- | --- |
| `NDVI_1day` | `string` | NDVI on the day prior to ignition | https://www.ncei.noaa.gov/products/climate-data-records/normalized-difference-vegetation-index |
| `NDVI_min` | `string` | Monthly minimum NDVI for the point of ignition in the 12 months prior to fire discovery | https://www.ncei.noaa.gov/products/climate-data-records/normalized-difference-vegetation-index |
| `NDVI_max` | `string` | Monthly maximum NDVI for the point of ignition in the 12 months prior to fire discovery | https://www.ncei.noaa.gov/products/climate-data-records/normalized-difference-vegetation-index |
| `NDVI_mean` | `string` | Monthly mean NDVI for the point of ignition in the 12 months prior to fire discovery | https://www.ncei.noaa.gov/products/climate-data-records/normalized-difference-vegetation-index |
| `EVH` | `double` | Existing Vegetation Height - average height of the dominant vegetation (m) | https://landfire.gov/evh.php |
| `EVT` | `double` | Existing Vegetation Type - complexes of plant communities representing NatureServe's terrestrial ecological systems classification | https://landfire.gov/evh.php |
| `EVH_1km` | `string` | Existing Vegetation Height in 1 km radius - average height of the dominant vegetation | https://landfire.gov/evh.php |
| `EVT_1km` | `string` | Existing Vegetation Type in 1 km radius - complexes of plant communities representing NatureServe's terrestrial Ecological Systems classification | https://landfire.gov/evh.php |
| `EVC` | `string` | Existing Vegetation Cover - vertically projected percent cover of the live canopy layer for a specific area (%) | https://landfire.gov/evh.php |
| `EVC_1km` | `string` | Existing Vegetation Cover in 1 km radius - vertically projected percent cover of the live canopy layer for a specific area (%) | https://landfire.gov/evh.php |
| `rpms` | `string` | Annual vegetation biomass production at the ignition point | https://www.fs.usda.gov/rmrs/projects/development-rangeland-production-monitoring-service-could-improve-rangela |
| `rpms_1km` | `string` | Annual vegetation production in a 1 km radius around the ignition point | https://www.fs.usda.gov/rmrs/projects/development-rangeland-production-monitoring-service-could-improve-rangela |
| `Mang_Type` | `string` | The Manager type (Mang_Type) domain code and Manager Type domain description (MngTp_Desc) describes the general land manager description standardized for the U.S. See PAD-US Data Manual for “Agency Name to Agency Type Crosswalk” or geodatabase look up table for full domain descriptions. The domain code 'UNK' is assigned to non-padus areas within Census state boundaries. | https://www.usgs.gov/core-science-systems/science-analytics-and-synthesis/gap/pad-us-data-manual |
| `Mang_Name` | `string` | The Manager Name (Mang_Nm) domain code and Manager Name domain description (MngNm_Desc) describe the land manager or administrative agency standardized for the U.S. See PAD-US Data Manual or geodatabase look up table for 'Agency Name'. The domain code 'UNK' is assigned to non-padus areas within Census state boundaries. | https://www.usgs.gov/core-science-systems/science-analytics-and-synthesis/gap/pad-us-data-manual |
| `Des_Tp` | `string` | The Designation Type (Des_Tp) domain code and Designation Type (Des_TpDesc) domain description define the unit's land management designation standardized for the U.S. (e.g. 'Area of Critical Environmental Concern', 'Wilderness Area', 'State Park', 'Local Recreation Area', 'Conservation Easement'). See the PAD-US Data Manual for a crosswalk of 'Designation Type' from source data where 'Local Designation Type' may include related designations in various formats (e.g. NWSR, National Recreation River, National Scenic River, Eligible - Recreational, Eligible - Wild, etc.). 'Designation Type' supports PAD-US queries and the categorical assignment of conservation measures (i.e. 'GAP Status Code', 'IUCN Category') and 'Public Access' in the absence of other information. The domain code 'UNK' is assigned to non-padus areas within the Census state boundary. It is not recommended to use Designation Type (Des_Tp) to query area (GIS_Acres) for specific designation types in the Raster Analysis Files as this field describes the result of the prioritization process to remove overlapping designations. Use the full inventory geodatabase (PAD_US3_0.gdb, https://doi.org/10.5066/P9Q9LQ4B ) for Designation Type (Des_Tp) queries to obtain the original boundary area. | https://www.usgs.gov/core-science-systems/science-analytics-and-synthesis/gap/pad-us-data-manual |
| `GAP_Sts` | `string` | The 'GAP Status Code' domain code (GAP_Sts) and 'GAP Status Code' domain description (GAP_StsDes) classify management intent to conserve biodiversity. See PAD-US Data Manual for more information. The domain code '4' is assigned to non-padus areas within the Census state boundary. See PAD-US Data Manual for more information, including the GAP Status Code Assignment reference document that includes detailed GAP Status Code definitions, assumptions, criteria, and assignment methods. | https://www.usgs.gov/core-science-systems/science-analytics-and-synthesis/gap/pad-us-data-manual |
| `GAP_Prity` | `string` | The GAP Status Code reclassified to maintain prioritization during the Raster Analysis File development process. The GAP Priority (GAP_Prity) field was added during the Vector Analysis File prioritization process to facilitate rasterization from the vector file, as rasters prioritize higher numbers (Gap_Sts 1 becomes Gap_Prity 9, Gap_Sts 2 becomes Gap_Prity 8, Gap_Sts 3 becomes Gap_Prity 7, Gap_Sts 4 becomes Gap_Prity 6, Non-PADUS areas included through the boundaries of interest to stakeholders (State, Congressional District, County, Department of the Interior Region, EcoRegions I-IV, Landscape Conservation Cooperative, Urban Areas) | https://www.usgs.gov/core-science-systems/science-analytics-and-synthesis/gap/pad-us-data-manual |

---

### HUMAN COLUMNS

| Column Name | Data Type | Description | Reference / Notes |
| --- | --- | --- | --- |
| `NWCG_CAUSE_CLASSIFICATION` | `string` | Broad classification of the reason the fire occurred (Human, Natural, Missing data/not specified/undetermined) | |
| `NWCG_GENERAL_CAUSE` | `string` | Event or circumstance that started a fire or set the stage for its occurrence (Arson/incendiarism, Debris and open burning, Equipment and vehicle use, Firearms and explosives use, Fireworks, Misuse of fire by a minor, Natural, Power generation/transmission/distribution, Railroad operations and maintenance, Recreation and ceremony, Smoking, Other causes, Missing data/not specified/undetermined | |
| `OWNER_DESCR` | `string` | Name of primary owner or entity responsible for managing the land at the point of origin of the fire at the time of the incident | |
| `SDI` | `double` | Suppression Difficulty Index (Rodriguez y Silva et al. 2020): relative difficulty of fire control | https://firenet365.sharepoint.com/sites/RiskManagementAssistance/Shared%20Documents/Forms/AllItems.aspx?ga=1&id=%2Fsites%2FRiskManagementAssistance%2FShared%20Documents%2FRMA%20Fires%2F%2BRMA%20Dashboard%20Analytics%2FSuppression%20Difficulty%20Index%20%28SDI%29%2F2022%2FRaster&viewid=3762ae89%2Dac1f%2D4678%2D9b67%2Ddf3979859dfe |
| `No_FireStation_5km` | `double` | Number of fire stations in a 5 km radius around the fire ignition point | https://hifld-geoplatform.opendata.arcgis.com/datasets/0ccaf0c53b794eb8ac3d3de6afdb3286_0/explore?location=40.454087%2C-120.631622%2C4.31 |
| `No_FireStation_10km` | `double` | Number of fire stations in a 10 km radius around the fire ignition point | https://hifld-geoplatform.opendata.arcgis.com/datasets/0ccaf0c53b794eb8ac3d3de6afdb3286_0/explore?location=40.454087%2C-120.631622%2C4.32 |
| `No_FireStation_20km` | `double` | Number of fire stations in a 20 km radius around the fire ignition point | https://hifld-geoplatform.opendata.arcgis.com/datasets/0ccaf0c53b794eb8ac3d3de6afdb3286_0/explore?location=40.454087%2C-120.631622%2C4.33 |
| `road_common_name_dis` | `double` | Distance from common name road (m) | https://www.census.gov/geographies/mapping-files/time-series/geo/tiger-line-file.html |
| `Population` | `double` | Population density at the fire ignition point | https://hub.worldpop.org/geodata/summary?id=44751 |
| `Popo_1km` | `double` | Average population density within a 1 km radius around the fire ignition point | https://hub.worldpop.org/geodata/summary?id=44751 |
| `GDP` | `double` | Annual Gross Domestic Product Per Capita | https://datadryad.org/stash/dataset/doi:10.5061/dryad.dk1j |
| `GHM` | `double` | Cumulative measure of the human modification of lands within 1 km of the fire ignition point | https://sedac.ciesin.columbia.edu/data/set/lulc-human-modification-terrestrial-systems |
| `EPL_AGE65` | `double` | Percentile percentage of persons aged 65 and older estimate | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `EPL_AGE17` | `double` | Percentile percentage of persons aged 17 and younger estimate | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `EPL_DISABL` | `double` | Percentile percentage of civilian noninstitutionalized population with a disability estimate | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `EPL_SNGPNT` | `double` | Percentile percentage of single parent households with children under 18 estimate | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `RPL_THEME3` | `double` | Percentile ranking for Minority Status/Language theme | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `EPL_MINRTY` | `double` | Percentile percentage minority (all persons except white, non-Hispanic) estimate | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `EPL_LIMENG` | `double` | Percentile percentage of persons (age 5+) who speak English "less than well" estimate | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `RPL_THEME4` | `double` | Percentile ranking for Housing Type/Transportation theme | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `EPL_MUNIT` | `double` | Percentile percentage housing in structures with 10 or more units estimate | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `EPL_MOBILE` | `double` | Percentile percentage mobile homes estimate | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `EPL_CROWD` | `double` | Percentile percentage households with more people than rooms estimate | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `EPL_NOVEH` | `double` | Percentile percentage households with no vehicle available estimate | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `EPL_GROUPQ` | `double` | Percentile percentage of persons in group quarters estimate | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `RPL_THEMES` | `double` | Overall percentile ranking | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `RPL_THEME1` | `double` | Percentile ranking for Socioeconomic theme summary | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `EPL_POV` | `double` | Percentile Percentage of persons below poverty estimate | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `EPL_UNEMP` | `double` | Percentile Percentage of civilian (age 16+) unemployed estimate | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `EPL_PCI` | `double` | Percentile per capita income estimate | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `EPL_NOHSDP` | `double` | Percentile Percentage of persons with no high school diploma (age 25+) estimate | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `RPL_THEME2` | `double` | Percentile ranking for Household Composition theme summary | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `EPL_AGE65` | `double` | Percentile percentage of persons aged 65 and older estimate | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `EPL_AGE17` | `double` | Percentile percentage of persons aged 17 and younger estimate | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `EPL_DISABL` | `double` | Percentile percentage of civilian noninstitutionalized population with a disability estimate | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `EPL_SNGPNT` | `double` | Percentile percentage of single parent households with children under 18 estimate | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `RPL_THEME3` | `double` | Percentile ranking for Minority Status/Language theme | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `EPL_MINRTY` | `double` | Percentile percentage minority (all persons except white, non-Hispanic) estimate | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `EPL_LIMENG` | `double` | Percentile percentage of persons (age 5+) who speak English "less than well" estimate | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `RPL_THEME4` | `double` | Percentile ranking for Housing Type/Transportation theme | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `EPL_MUNIT` | `double` | Percentile percentage housing in structures with 10 or more units estimate | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `EPL_MOBILE` | `double` | Percentile percentage mobile homes estimate | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `EPL_CROWD` | `double` | Percentile percentage households with more people than rooms estimate | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `EPL_NOVEH` | `double` | Percentile percentage households with no vehicle available estimate | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `EPL_GROUPQ` | `double` | Percentile percentage of persons in group quarters estimate | https://www.atsdr.cdc.gov/placeandhealth/svi/data_documentation_download.html |
| `DF_PFS` | `double` | Diagnosed diabetes among adults aged greater than or equal to 18 years (percentile) | |
| `AF_PFS` | `double` | Current asthma among adults aged greater than or equal to 18 years (percentile) | |
| `HDF_PFS` | `double` | Coronary heart disease among adults aged greater than or equal to 18 years (percentile) | |
| `DSF_PFS` | `double` | Diesel particulate matter exposure (percentile) | |
| `EBF_PFS` | `double` | Energy burden (percentile) | |
| `EALR_PFS` | `double` | Expected agricultural loss rate (Natural Hazards Risk Index) (percentile) | |
| `EBLR_PFS` | `double` | Expected building loss rate (Natural Hazards Risk Index) (percentile) | |
| `EPLR_PFS` | `double` | Expected population loss rate (Natural Hazards Risk Index) (percentile) | |
| `HBF_PFS` | `double` | Housing burden (percent) (percentile) | |
| `LLEF_PFS` | `double` | Low life expectancy (percentile) | |
| `LIF_PFS` | `double` | Linguistic isolation (percent) (percentile) | |
| `LMI_PFS` | `double` | Low median household income as a percent of area median income (percentile) | |
| `MHVF_PFS` | `double` | Median value ($) of owner-occupied housing units (percentile) | |
| `PM25F_PFS` | `double` | PM2.5 in the air (percentile) | |
| `HSEF` | `double` | Percent individuals age 25 or over with less than high school degree | |
| `P100_PFS` | `double` | Percent of individuals < 100% Federal Poverty Line (percentile) | |
| `P200_PFS` | `double` | Percent of individuals below 200% Federal Poverty Line (percentile | |
| `LPF_PFS` | `double` | Percent pre-1960s housing (lead paint indicator) (percentile) | |
| `NPL_PFS` | `double` | Proximity to NPL sites (percentile) | |
| `RMP_PFS` | `double` | Proximity to Risk Management Plan (RMP) facilities (percentile) | |
| `TSDF_PFS` | `double` | Proximity to hazardous waste sites (percentile) | |
| `TPF` | `double` | Total population | |
| `TF_PFS` | `double` | Traffic proximity and volume (percentile) | |
| `UF_PFS` | `double` | Unemployment (percent) (percentile) | |
| `WF_PFS` | `double` | Wastewater discharge (percentile) | |
| `M_WTR` | `double` | Water Factor (Definition M*) | Definition M: True / False variable for whether a tract is a Disadvantaged Community (DAC) |
| `M_WKFC` | `double` | Workforce Factor (Definition M) | |
| `M_CLT` | `double` | Climate Factor (Definition M) | |
| `M_ENY` | `double` | Energy Factor (Definition M) | |
| `M_TRN` | `double` | Transportation Factor (Definition M) | |
| `M_HSG` | `double` | Housing Factor (Definition M) | |
| `M_PLN` | `double` | Pollution Factor (Definition M) | |
| `M_HLTH` | `double` | Health Factor (Definition M) | |
| `SM_C` | `double` | Definition M (communities) | |
| `SM_PFS` | `double` | Definition M (percentile) | |
| `EPLRLI` | `double` | Greater than or equal to the 90th percentile for expected population loss rate, is low income, and has a low percent of higher ed students? | |
| `EALRLI` | `double` | Greater than or equal to the 90th percentile for expected agriculture loss rate, is low income, and has a low percent of higher ed students? | |
| `EBLRLI` | `double` | Greater than or equal to the 90th percentile for expected building loss rate, is low income, and has a low percent of higher ed students? | |
| `PM25LI` | `double` | Greater than or equal to the 90th percentile for PM2.5 exposure, is low income, and has a low percent of higher ed students? | |
| `EBLI` | `double` | Greater than or equal to the 90th percentile for energy burden, is low income, and has a low percent of higher ed students? | |
| `DPMLI` | `double` | Greater than or equal to the 90th percentile for diesel particulate matter, is low income, and has a low percent of higher ed students? | |
| `TPLI` | `double` | Greater than or equal to the 90th percentile for traffic proximity, is low income, and has a low percent of higher ed students | |
| `LPMHVLI` | `double` | Greater than or equal to the 90th percentile for lead paint, the median house value is less than 90th percentile, is low income, and has a low percent of higher ed students? | |
| `HBLI` | `double` | Greater than or equal to the 90th percentile for housing burden, is low income, and has a low percent of higher ed students? | |
| `RMPLI` | `double` | Greater than or equal to the 90th percentile for proximity to RMP sites, is low income, and has a low percent of higher ed students? | |
| `SFLI` | `double` | Greater than or equal to the 90th percentile for proximity to superfund sites, is low income, and has a low percent of higher ed students? | |
| `HWLI` | `double` | Greater than or equal to the 90th percentile for proximity to hazardous waste facilities, is low income, and has a low percent of higher ed students? | |
| `WDLI` | `double` | Greater than or equal to the 90th percentile for wastewater discharge, is low income, and has a low percent of higher ed students? | |
| `DLI` | `double` | Greater than or equal to the 90th percentile for diabetes, is low income, and has a low percent of higher ed students? | |
| `ALI` | `double` | Greater than or equal to the 90th percentile for asthma, is low income, and has a low percent of higher ed students | |
| `HDLI` | `double` | Greater than or equal to the 90th percentile for heart disease, is low income, and has a low percent of higher ed students? | |
| `LLELI` | `double` | Greater than or equal to the 90th percentile for low life expectancy, is low income, and has a low percent of higher ed students? | |
| `LILHSE` | `double` | Greater than or equal to the 90th percentile for households in linguistic isolation, has low HS attainment, and has a low percent of higher ed students? | |
| `PLHSE` | `double` | Greater than or equal to the 90th percentile for households at or below 100% federal poverty level, has low HS attainment, and has a low percent of higher ed students? | |
| `LMILHSE` | `double` | Greater than or equal to the 90th percentile for low median household income as a percent of area median income, has low HS attainment, and has a low percent of higher ed students? | |
| `ULHSE` | `double` | Greater than or equal to the 90th percentile for unemployment, has low HS attainment, and has a low percent of higher ed students? | |
| `EPL_ET` | `double` | Greater than or equal to the 90th percentile for expected population loss | |
| `EAL_ET` | `double` | Greater than or equal to the 90th percentile for expected agricultural loss | |
| `EBL_ET` | `double` | Greater than or equal to the 90th percentile for expected building loss | |
| `EB_ET` | `double` | Greater than or equal to the 90th percentile for energy burden | |
| `PM25_ET` | `double` | Greater than or equal to the 90th percentile for pm2.5 exposure | |
| `DS_ET` | `double` | Greater than or equal to the 90th percentile for diesel particulate matter | |
| `TP_ET` | `double` | Greater than or equal to the 90th percentile for traffic proximity | |
| `LPP_ET` | `double` | Greater than or equal to the 90th percentile for lead paint and the median house value is less than 90th percentile | |
| `HB_ET` | `double` | Greater than or equal to the 90th percentile for housing burden | |
| `RMP_ET` | `double` | Greater than or equal to the 90th percentile for RMP proximity | |
| `NPL_ET` | `double` | Greater than or equal to the 90th percentile for NPL (superfund sites) proximity | |
| `TSDF_ET` | `double` | Greater than or equal to the 90th percentile for proximity to hazardous waste sites | |
| `WD_ET` | `double` | Greater than or equal to the 90th percentile for wastewater discharge | |
| `DB_ET` | `double` | Greater than or equal to the 90th percentile for diabetes | |
| `A_ET` | `double` | Greater than or equal to the 90th percentile for asthma | |
| `HD_ET` | `double` | Greater than or equal to the 90th percentile for heart disease | |
| `LLE_ET` | `double` | Greater than or equal to the 90th percentile for low life expectancy | |
| `UN_ET` | `double` | Greater than or equal to the 90th percentile for unemployment | |
| `LISO_ET` | `double` | Greater than or equal to the 90th percentile for households in linguistic isolation | |
| `POV_ET` | `double` | Greater than or equal to the 90th percentile for households at or below 100% federal poverty level | |
| `LMI_ET` | `double` | Greater than or equal to the 90th percentile for low median household income as a percent of area median income | |
| `IA_LMI_ET` | `double` | Low median household income as a percent of territory median income in 2009 exceeds 90th percentile | |
| `IA_UN_ET` | `double` | Unemployment (percent) in 2009 exceeds 90th percentile | |
| `IA_POV_ET` | `double` | Percentage households below 100% of federal poverty line in 2009 exceeds 90th percentile | |
| `IAULHSE` | `double` | Greater than or equal to the 90th percentile for unemployment and has low HS education in 2009 (island areas)? | |
| `IAPLHSE` | `double` | Greater than or equal to the 90th percentile for households at or below 100% federal poverty level and has low HS education in 2009 (island areas)? | |
| `IALMILHSE` | `double` | Greater than or equal to the 90th percentile for low median household income as a percent of area median income and has low HS education in 2009 (island areas)? | |
| `LHE` | `double` | Low high school education and low percent of higher ed students | |
| `IALHE` | `double` | Low high school education in 2009 (island areas) | |
| `M_CLT_EOMI` | `double` | At least one climate threshold exceeded | |
| `M_ENY_EOMI` | `double` | At least one energy threshold exceeded | |
| `M_TRN_EOMI` | `double` | At least one traffic threshold exceeded | |
| `M_HSG_EOMI` | `double` | At least one housing threshold exceeded | |
| `M_PLN_EOMI` | `double` | At least one pollution threshold exceeded | |
| `M_WTR_EOMI` | `double` | At least one water threshold exceeded | |
| `M_HLTH_102` | `double` | At least one health threshold exceeded | |
| `M_WKFC_103` | `double` | At least one workforce threshold exceeded | |
| `FPL200S` | `double` | Is low income? | |
| `M_WKFC_105` | `double` | Both workforce socioeconomic indicators exceeded | |
| `M_EBSI` | `double` | Is low income and has a low percent of higher ed students? | |
| `TC` | `double` | Total threshold criteria exceeded | |
| `CC` | `double` | Total categories exceeded | |
| `CA` | `double` | Percent enrollment in college or graduate school | |
| `NCA` | `double` | Percent of population not currently enrolled in college or graduate school | Percent of residents who are not currently enrolled in higher ed |
| `CA_LT20` | `double` | Percent higher ed enrollment rate is less than 20% | |
