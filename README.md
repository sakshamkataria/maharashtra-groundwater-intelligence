# Maharashtra Groundwater Intelligence

A Streamlit application for exploratory analysis of historical CGWB groundwater monitoring observations in Maharashtra.

## Included features

- Dataset overview and annual groundwater summaries
- Geographic monitoring-location visualization
- District-wise comparison
- Historical station explorer
- Matched pre-monsoon / post-monsoon analysis
- Exploratory next-observation groundwater-depth estimate using a Random Forest model

## Data

The application uses the Maharashtra CGWB manual quarterly groundwater dataset for 1996–2020, from the single historical CSV used in the project. The bundled application CSV is derived from the original file supplied for this project.

Source portal: https://nwdp.nwic.gov.in/

The source CSV contains 106,507 records. The application data preserves the original measurement in `gwl_m_bgl_raw` and treats records equal to 99.99 m as unavailable in the analytical `gwl_m_bgl` field because they were flagged as suspected special values during the project's data-quality review. Negative, zero and other high measurements are retained.

The data ends in November 2020. The prediction page is a retrospective modelling demonstration and is not a current groundwater forecast or an official groundwater-stress assessment.

## Project structure

```text
maharashtra_groundwater_intelligence/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── data/
│   └── Maharashtra_Groundwater_Cleaned_1996_2020.csv
└── models/
    ├── groundwater_rf_model.joblib
    └── model_metrics.json
```

## Run locally

1. Install Python 3.10–3.13.
2. Open a terminal in this folder.
3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Start Streamlit:

   ```bash
   streamlit run app.py
   ```

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository.
2. Upload `app.py`, `train_model.py`, `requirements.txt`, `README.md`, and the `data/` and `models/` folders.
3. In Streamlit Community Cloud, select the repository and set the main file path to `app.py`.
4. Deploy.

The data and model files must be included in the repository for the app to work without uploading files at runtime. Keep the repository public for the standard free Community Cloud deployment workflow.

## Model methodology

The model estimates the next recorded groundwater measurement from:

- The previous valid measurement at the same monitoring series
- The elapsed days between measurements
- The target observation month represented by sine/cosine features
- Latitude and longitude

A chronological validation split is used:

- Training targets: 1996–2016
- Test targets: 2017–2020

The validation compares a previous-reading baseline, Ridge Regression and Random Forest Regression. The selected Random Forest is then refitted on all eligible historical lagged observations for the application demonstration. Model results are recorded in `models/model_metrics.json`.

To reproduce model training and evaluation after installing requirements:

```bash
python train_model.py
```

## Important limitations

- Station-series identifiers are analytical keys generated from the source station name, district code and coordinates; they are not official unique CGWB well IDs.
- The map shows coordinate-level monitoring summaries, not an administrative boundary or official taluka stress map.
- District summaries can be affected by changes in monitoring coverage and should not be interpreted as official district groundwater-resource assessments.
- Groundwater depth in metres below ground level (m bgl) is depth below the ground surface: a larger number means the water table is deeper.
- The regression output is a retrospective, one-step-ahead model estimate and should not be used for operational water-resource decisions.
