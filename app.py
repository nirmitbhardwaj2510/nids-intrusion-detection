import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

# ── Load saved objects ──
xgb_binary    = joblib.load('xgb_binary.pkl')
xgb_multi     = joblib.load('xgb_multi.pkl')
le            = joblib.load('label_encoder.pkl')
feature_names = joblib.load('feature_names.pkl')

# ── Page config ──
st.set_page_config(
    page_title="NIDS – Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide"
)

# ── Header ──
st.title("🛡️ Network Intrusion Detection System")
st.markdown("**ML-powered real-time network traffic classifier using XGBoost + NSL-KDD dataset**")
st.divider()

# ── Sidebar inputs ──
st.sidebar.header("🔧 Input Network Traffic Features")

duration           = st.sidebar.number_input("Duration (seconds)", min_value=0, value=0)
src_bytes          = st.sidebar.number_input("Source Bytes", min_value=0, value=105)
dst_bytes          = st.sidebar.number_input("Destination Bytes", min_value=0, value=146)
count              = st.sidebar.number_input("Count (connections in 2 sec)", min_value=0, value=1)
srv_count          = st.sidebar.number_input("Srv Count", min_value=0, value=1)
dst_host_count     = st.sidebar.number_input("Dst Host Count", min_value=0, value=255)
dst_host_srv_count = st.sidebar.number_input("Dst Host Srv Count", min_value=0, value=10)
serror_rate        = st.sidebar.slider("SYN Error Rate", 0.0, 1.0, 0.0)
rerror_rate        = st.sidebar.slider("REJ Error Rate", 0.0, 1.0, 0.0)
same_srv_rate      = st.sidebar.slider("Same Service Rate", 0.0, 1.0, 1.0)
diff_srv_rate      = st.sidebar.slider("Diff Service Rate", 0.0, 1.0, 0.0)
logged_in          = st.sidebar.selectbox("Logged In", [0, 1])
protocol_type      = st.sidebar.selectbox("Protocol Type", ['tcp', 'udp', 'icmp'])
service            = st.sidebar.selectbox("Service", ['http', 'ftp', 'smtp', 'ssh', 'dns',
                                                       'ftp_data', 'private', 'other'])
flag               = st.sidebar.selectbox("Flag", ['SF', 'S0', 'REJ', 'RSTR', 'SH',
                                                    'RSTO', 'S1', 'S2', 'S3', 'OTH'])

# ── Predict button ──
if st.sidebar.button("🚀 Predict", use_container_width=True):

    # Build input dict with all zeros first
    input_dict = {col: 0 for col in feature_names}

    # Fill known numeric features
    input_dict['duration']           = duration
    input_dict['src_bytes']          = src_bytes
    input_dict['dst_bytes']          = dst_bytes
    input_dict['count']              = count
    input_dict['srv_count']          = srv_count
    input_dict['dst_host_count']     = dst_host_count
    input_dict['dst_host_srv_count'] = dst_host_srv_count
    input_dict['serror_rate']        = serror_rate
    input_dict['rerror_rate']        = rerror_rate
    input_dict['same_srv_rate']      = same_srv_rate
    input_dict['diff_srv_rate']      = diff_srv_rate
    input_dict['logged_in']          = logged_in

    # Fill one-hot encoded columns
    proto_col = f'protocol_type_{protocol_type}'
    if proto_col in input_dict:
        input_dict[proto_col] = 1

    service_col = f'service_{service}'
    if service_col in input_dict:
        input_dict[service_col] = 1

    flag_col = f'flag_{flag}'
    if flag_col in input_dict:
        input_dict[flag_col] = 1

    # Create dataframe
    input_df = pd.DataFrame([input_dict])

    # ── Binary Prediction ──
    binary_pred = xgb_binary.predict(input_df)[0]
    binary_prob = xgb_binary.predict_proba(input_df)[0]

    # ── Multiclass Prediction ──
    multi_pred_encoded = xgb_multi.predict(input_df)[0]
    multi_pred_label   = le.inverse_transform([multi_pred_encoded])[0]

    # ── Results ──
    col1, col2, col3 = st.columns(3)

    with col1:
        if binary_pred == 0:
            st.success("## 🟢 NORMAL TRAFFIC")
            st.metric("Confidence", f"{binary_prob[0]*100:.1f}%")
        else:
            st.error("## 🔴 ATTACK DETECTED")
            st.metric("Confidence", f"{binary_prob[1]*100:.1f}%")

    with col2:
        st.info(f"## Attack Type: {multi_pred_label}")
        attack_descriptions = {
            'normal' : '✅ Legitimate traffic',
            'DoS'    : '💥 Denial of Service Attack',
            'Probe'  : '🔍 Network Scanning / Probe',
            'R2L'    : '🔓 Remote to Local Attack',
            'U2R'    : '⚠️ User to Root Escalation'
        }
        st.write(attack_descriptions.get(multi_pred_label, ''))

    with col3:
        st.subheader("📊 Class Probabilities")
        prob_df = pd.DataFrame({
            'Class'       : ['Normal', 'Attack'],
            'Probability' : [f"{binary_prob[0]*100:.1f}%",
                             f"{binary_prob[1]*100:.1f}%"]
        })
        st.dataframe(prob_df, hide_index=True, use_container_width=True)

    st.divider()

    # ── SHAP Bar Plot ──
    st.subheader("🔍 SHAP Explainability — Why this prediction?")
    explainer   = shap.TreeExplainer(xgb_binary)
    shap_values = explainer.shap_values(input_df)

    shap_df = pd.DataFrame({
        'Feature'    : feature_names,
        'SHAP Value' : shap_values[0]
    })
    shap_df = shap_df.reindex(shap_df['SHAP Value'].abs().sort_values(ascending=False).index)
    shap_df = shap_df.head(10)

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ['#ff4b4b' if v > 0 else '#4b9eff' for v in shap_df['SHAP Value']]
    ax.barh(shap_df['Feature'], shap_df['SHAP Value'], color=colors)
    ax.axvline(x=0, color='black', linewidth=0.8)
    ax.set_xlabel('SHAP Value')
    ax.set_title('Top 10 Features — Red = pushes toward ATTACK, Blue = pushes toward NORMAL')
    ax.invert_yaxis()
    plt.tight_layout()
    st.pyplot(fig)

    # ── Top contributing features table ──
    st.subheader("📈 Top Features Driving This Prediction")
    shap_df_table = pd.DataFrame({
        'Feature'    : feature_names,
        'SHAP Value' : shap_values[0],
        'Input Value': input_df.iloc[0].values
    })
    shap_df_table['Abs SHAP'] = shap_df_table['SHAP Value'].abs()
    shap_df_table = shap_df_table.sort_values('Abs SHAP', ascending=False).head(10)

    st.dataframe(
        shap_df_table[['Feature', 'Input Value', 'SHAP Value']].reset_index(drop=True),
        use_container_width=True
    )

else:
    st.info("👈 Set network traffic features in the sidebar and click **Predict** to classify traffic.")

    st.subheader("📌 About this Project")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
        **Dataset:** NSL-KDD
        **Models:** XGBoost (Binary + Multiclass)
        **Classes:** Normal, DoS, Probe, R2L, U2R
        **Explainability:** SHAP Force Plots
        """)
    with col2:
        st.markdown("""
        **Training Accuracy:** 99.95%
        **Test Accuracy:** 79% (concept drift)
        **Features:** 119 (after encoding)
        **SMOTE:** Applied for class balancing
        """)
