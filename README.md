# Solar Lab | ANN–MPPT
Final practical project — Engineering AI Project Lab, 24 December 2026.

## Goal
Predict the voltage at maximum power (Vmp) from irradiance G and cell temperature T using ANN regression. The app is a prediction prototype, not a closed-loop MPPT controller.

## Data and method
- 800 seeded random training cases, 187 separate deterministic grid test cases (200–1000 W/m², 15–65 °C).
- Reference Vmp, Imp, Pmp are computed using an ideal single-diode model (Rs=0, Rsh=∞) with explicitly illustrative 60-cell module assumptions in `train_model.py`. This is not measured data or a validated commercial-module model.
- ANN: 2 → 16 → 8 → 1, tanh, L-BFGS, fixed seed; input and target scaling fitted only on training data. Linear regression is the regression baseline. The test grid is held out from fitting; both models approximate the same simulator. No claims about real-world controller efficiency.
- `data/session5_toy_data.csv` is the original 18-row teaching example, kept for comparison and not used in this final training experiment.

## Run in Colab
Upload `Final_ANN_MPPT_Colab.ipynb` to https://colab.research.google.com/ and run in order. It writes the two Python files and prepares the dataset/metrics, then starts Streamlit. The Colab port proxy may not work on all browsers/runtimes; if so, use the local or Community Cloud method below. Keep the runtime connected during the demonstration.

## Run locally
```bash
python -m pip install -r requirements.txt
python train_model.py
streamlit run streamlit_app.py
```
The app retrains deterministically at startup (cached), so it does not require a saved model from a different scikit-learn version.

## GitHub / Streamlit Community Cloud
Upload these project contents to your repository, for example under `projects/01_solar_mppt/`. Keep `streamlit_app.py`, `train_model.py` and `requirements.txt` together. For easiest Cloud deployment, use a dedicated repo with these files at its root; set Main file path to `streamlit_app.py` at https://share.streamlit.io/. Do not upload credentials or unpublished partner data without permission.

## Research next step
Use the actual PV module parameters and MATLAB/Simulink data; hold out unseen operating profiles and validate against the physical system. Add voltage control, converter, battery protection, and compare P&O, IncCond and ANN under identical scenarios using tracking time, ripple, tracking efficiency and battery stability. Linear regression is NOT a classical MPPT controller.
