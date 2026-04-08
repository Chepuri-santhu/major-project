import pandas as pd
df = pd.read_csv('upi_transactions_2024.csv')
print("Class distribution:")
print(df['fraud_flag'].value_counts())
