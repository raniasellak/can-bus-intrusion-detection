import pandas as pd
from sklearn.ensemble import IsolationForest

# 1. Charger le CSV
df = pd.read_csv("GEM_Attack_Scenario_Labeled_Clean.csv")

# 2. Convertir data0-data7 de hexadécimal vers entier
data_columns = ['data0', 'data1', 'data2', 'data3', 'data4', 'data5', 'data6', 'data7']
for col in data_columns:
    df[col] = df[col].apply(lambda x: int(x, 16))

# 3. Calculer l'IAT (temps depuis le dernier message du même ID)
df = df.sort_values(['arbitration_id', 'timestamp'])
df['IAT'] = df.groupby('arbitration_id')['timestamp'].diff()
df['IAT'] = df['IAT'].fillna(0)

# 4. Calculer le bus_load (messages par seconde)
df = df.sort_values('timestamp')
df['second_bin'] = df['timestamp'].astype(int)
bus_load = df.groupby('second_bin').size().rename('bus_load')
df = df.merge(bus_load, on='second_bin', how='left')

# 5. Entraîner le modèle avec les nouvelles features
features = ['dlc', 'data0', 'data1', 'data2', 'data3', 'data4', 'data5', 'data6', 'data7', 'IAT', 'bus_load']

model = IsolationForest(contamination=0.1, random_state=42)
model.fit(df[features])
df['predicted_anomaly'] = model.predict(df[features])

# 6. Résultats
print(df['predicted_anomaly'].value_counts())

comparison = df.groupby(['label', 'predicted_anomaly']).size()
print(comparison)