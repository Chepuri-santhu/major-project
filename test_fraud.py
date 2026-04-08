import pandas as pd
import pickle
import warnings
warnings.filterwarnings('ignore')

from app import predict_fraud

with open('fraud_detection_model.pkl', 'rb') as f:
    artifacts = pickle.load(f)

fraud_data = pd.DataFrame([{
    'transaction type': 'P2M',
    'merchant_category': 'Food',
    'amount (INR)': 85000,
    'transaction_status': 'FAILED',
    'hour_of_day': 2,
    'is_weekend': 1,
    'sender_age_group': '60+',
    'receiver_age_group': '18-25',
    'sender_state': 'Delhi',
    'sender_bank': 'SBI',
    'receiver_bank': 'Yes Bank',
    'device_type': 'Web',
    'network_type': '3G',
    'day_of_week': 'Saturday'
}])

normal_data = pd.DataFrame([{
    'transaction type': 'P2P',
    'merchant_category': 'Food',
    'amount (INR)': 500,
    'transaction_status': 'SUCCESS',
    'hour_of_day': 14,
    'is_weekend': 0,
    'sender_age_group': '26-35',
    'receiver_age_group': '26-35',
    'sender_state': 'Maharashtra',
    'sender_bank': 'HDFC',
    'receiver_bank': 'HDFC',
    'device_type': 'Android',
    'network_type': '5G',
    'day_of_week': 'Monday'
}])

print("Fraud Prediction:", predict_fraud(fraud_data, artifacts)[0:2])
print("Normal Prediction:", predict_fraud(normal_data, artifacts)[0:2])
