import joblib

xgb_binary = joblib.load("xgb_binary.pkl")
xgb_multi = joblib.load("xgb_multi.pkl")
le = joblib.load("label_encoder.pkl")
feature_names = joblib.load("feature_names.pkl")