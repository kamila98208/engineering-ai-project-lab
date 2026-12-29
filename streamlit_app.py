from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from train_model import train_and_evaluate, pv_mpp, FEATURES

st.set_page_config(page_title='Solar Lab | ANN–MPPT', page_icon='☀️', layout='wide')

@st.cache_resource
def load_experiment():
    return train_and_evaluate()

ann, train, test, scores = load_experiment()
st.title('Solar Lab | ANN–MPPT')
st.caption('Engineering AI Project Lab · Interactive regression prototype')
st.info('Simulation only: ideal single-diode model with illustrative parameters. Not a validated PV controller or a hardware test.')
with st.sidebar:
    st.header('Operating conditions')
    g = st.slider('Irradiance G (W/m²)', 200, 1000, 850, 10)
    t = st.slider('Cell temperature T (°C)', 15, 65, 35)
    st.caption('Inputs are limited to the simulated operating range.')
    st.markdown('**Model:** 2 → 16 → 8 → 1\n\n**Output:** Vmp reference estimate')
    st.markdown('**Data:** 800 train / 187 independent grid test cases')

sample = pd.DataFrame([[g,t]], columns=FEATURES)
pred = float(ann.predict(sample)[0])
v, i, p = pv_mpp([g], [t]); v, i, p = float(v[0]), float(i[0]), float(p[0])
a,b,c,d = st.columns(4)
a.metric('ANN predicted Vmp', f'{pred:.3f} V')
b.metric('Simulated reference Vmp', f'{v:.3f} V')
c.metric('Absolute error', f'{abs(pred-v):.3f} V')
d.metric('Reference Pmp', f'{p:.1f} W')

prediction, evaluation, dataset = st.tabs(['Prediction', 'Evaluation', 'Dataset & export'])
with prediction:
    st.subheader('Sensitivity to operating conditions')
    gs = np.linspace(200, 1000, 100)
    inputs = pd.DataFrame({'Irradiance':gs,'Temperature':np.full(len(gs),t)})
    ref = pv_mpp(gs,np.full(len(gs),t))[0]
    curve = pd.DataFrame({'Irradiance':gs,'ANN':ann.predict(inputs),'Simulated reference':ref}).set_index('Irradiance')
    st.line_chart(curve)
    st.caption('Cell temperature held constant. X-axis: W/m²; Y-axis: Vmp (V).')
    st.markdown('**Next step:** G, T → ANN → Vmp_ref → voltage controller → duty cycle → DC–DC converter. The closed loop is not implemented here.')
with evaluation:
    st.subheader('Independent test-grid results')
    a,b,c=st.columns(3)
    a.metric('ANN MAE', f'{scores["ANN"]["MAE"]:.4f} V')
    b.metric('ANN RMSE', f'{scores["ANN"]["RMSE"]:.4f} V')
    c.metric('ANN R²', f'{scores["ANN"]["R2"]:.6f}')
    st.dataframe(pd.DataFrame(scores).T, use_container_width=True)
    fig, ax=plt.subplots(figsize=(6,4))
    ax.scatter(test.Vmp, test.ANN_Vmp, s=12, alpha=.65, label='ANN')
    low,high=test.Vmp.min(),test.Vmp.max(); ax.plot([low,high],[low,high],'--',label='Ideal')
    ax.set(xlabel='Simulated Vmp (V)',ylabel='Predicted Vmp (V)');ax.legend();fig.tight_layout()
    st.pyplot(fig);plt.close(fig)
    st.caption('This comparison is ANN vs linear regression on a simulated regression task—not ANN vs conventional MPPT controllers.')
with dataset:
    st.subheader('Training dataset')
    st.dataframe(train.head(100),use_container_width=True)
    st.download_button('Download full training CSV',train.to_csv(index=False),'simulated_train.csv','text/csv')
    st.subheader('Worst ANN prediction errors')
    st.dataframe(test.sort_values('ANN_abs_error',ascending=False).head(10),use_container_width=True)
    st.download_button('Download test predictions',test.to_csv(index=False),'test_predictions.csv','text/csv')
