import pandas as pd
from predicator import *

def predict(data):

    input_dict = {col: 0 for col in feature_names}

    input_dict["duration"] = data.duration
    input_dict["src_bytes"] = data.src_bytes
    input_dict["dst_bytes"] = data.dst_bytes
    input_dict["count"] = data.count
    input_dict["srv_count"] = data.srv_count
    input_dict["dst_host_count"] = data.dst_host_count
    input_dict["dst_host_srv_count"] = data.dst_host_srv_count
    input_dict["serror_rate"] = data.serror_rate
    input_dict["rerror_rate"] = data.rerror_rate
    input_dict["same_srv_rate"] = data.same_srv_rate
    input_dict["diff_srv_rate"] = data.diff_srv_rate
    input_dict["logged_in"] = data.logged_in

    proto_col = f"protocol_type_{data.protocol_type}"
    service_col = f"service_{data.service}"
    flag_col = f"flag_{data.flag}"

    if proto_col in input_dict:
        input_dict[proto_col] = 1

    if service_col in input_dict:
        input_dict[service_col] = 1

    if flag_col in input_dict:
        input_dict[flag_col] = 1

    df = pd.DataFrame([input_dict])

    binary_pred = xgb_binary.predict(df)[0]
    binary_prob = xgb_binary.predict_proba(df)[0]

    multi_pred = xgb_multi.predict(df)[0]
    attack_type = le.inverse_transform([multi_pred])[0]

    return {
        "binary_prediction": int(binary_pred),
        "normal_probability": float(binary_prob[0]),
        "attack_probability": float(binary_prob[1]),
        "attack_type": attack_type
    }