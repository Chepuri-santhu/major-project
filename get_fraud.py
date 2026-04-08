import pandas as pd
df = pd.read_csv('upi_transactions_2024.csv')
print(df[df['fraud_flag'] == 1].iloc[0].to_dict())
