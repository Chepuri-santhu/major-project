import pandas as pd
df = pd.read_csv('upi_transactions_2024.csv')
fraud_cases = df[df['is_fraud'] == 1].head(1)
normal_cases = df[df['is_fraud'] == 0].head(1)
pd.set_option('display.max_columns', None)
print("--- FRAUD CASE ---")
print(fraud_cases.iloc[0].to_dict())
print("\n--- NORMAL CASE ---")
print(normal_cases.iloc[0].to_dict())
