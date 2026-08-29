# %%
import pandas as pd

# %%
df = pd.read_csv('GEM_Attack_Scenario_Labeled_Clean.csv')

# %%
print(df.head())

# %%
print(df.shape)

# %%
print(df.columns.tolist())

# %%
print(df.dtypes)

# %%
hex_cols = ['data0', 'data1', 'data2', 'data3', 'data4', 'data5', 'data6', 'data7']

for col in hex_cols:
    df[col] = df[col].apply(lambda x: int(x, 16))

print(df[hex_cols].head())
print(df[hex_cols].dtypes)

# %%
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
df['arbitration_id_encoded'] = le.fit_transform(df['arbitration_id'])

print(df[['arbitration_id', 'arbitration_id_encoded']].drop_duplicates())

# %%
# MODIFIÉ : on garde arbitration_id_encoded ET on ajoute timestamp comme feature
feature_cols = ['arbitration_id_encoded', 'timestamp',
                'data0', 'data1', 'data2', 'data3', 'data4', 'data5', 'data6', 'data7']

X = df[feature_cols]
y = df['Attack_Type']

print(X.head())
print(y.head())
print(y.value_counts())

# %%
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Taille X_train :", X_train.shape)
print("Taille X_test :", X_test.shape)
print("Répartition y_train :")
print(y_train.value_counts())
print("Répartition y_test :")
print(y_test.value_counts())

# %%
from sklearn.tree import DecisionTreeClassifier

model_dt = DecisionTreeClassifier(random_state=42)
model_dt.fit(X_train, y_train)

print("Modèle Decision Tree entraîné !")

# %%
y_pred_dt = model_dt.predict(X_test)

comparaison = pd.DataFrame({'Vraie valeur': y_test.values, 'Prédiction': y_pred_dt})
print(comparaison.head(10))

# %%
from sklearn.metrics import accuracy_score, classification_report

accuracy = accuracy_score(y_test, y_pred_dt)
print("Accuracy globale :", accuracy)

print("\nRapport détaillé par classe :")
print(classification_report(y_test, y_pred_dt))

# %%
print("Lignes uniques dans X :", X.drop_duplicates().shape[0], "sur", X.shape[0])

# %%
train_signatures = set(map(tuple, X_train.values))
test_signatures = list(map(tuple, X_test.values))

nb_fuite = sum(1 for sig in test_signatures if sig in train_signatures)
print("Lignes de X_test dont la combinaison existe déjà dans X_train :", nb_fuite, "sur", len(test_signatures))
print("Pourcentage de fuite :", round(100 * nb_fuite / len(test_signatures), 2), "%")

# %%
df_sorted = df.sort_values('timestamp').reset_index(drop=True)

train_parts = []
test_parts = []

for attack_type in df_sorted['Attack_Type'].unique():
    subset = df_sorted[df_sorted['Attack_Type'] == attack_type]
    split_idx = int(len(subset) * 0.8)
    train_parts.append(subset.iloc[:split_idx])
    test_parts.append(subset.iloc[split_idx:])

train_df = pd.concat(train_parts).sort_values('timestamp').reset_index(drop=True)
test_df = pd.concat(test_parts).sort_values('timestamp').reset_index(drop=True)

X_train_final = train_df[feature_cols]
y_train_final = train_df['Attack_Type']
X_test_final = test_df[feature_cols]
y_test_final = test_df['Attack_Type']

print("X_train_final :", X_train_final.shape)
print("X_test_final :", X_test_final.shape)
print(y_train_final.value_counts())
print(y_test_final.value_counts())

# %%
model_dt_final = DecisionTreeClassifier(random_state=42)
model_dt_final.fit(X_train_final, y_train_final)

y_pred_dt_final = model_dt_final.predict(X_test_final)

accuracy_final = accuracy_score(y_test_final, y_pred_dt_final)
print("Accuracy (split propre, avec ID + timestamp) :", accuracy_final)

print("\nRapport détaillé par classe :")
print(classification_report(y_test_final, y_pred_dt_final))

# %%
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test_final, y_pred_dt_final)
print("Confusion Matrix (Decision Tree) :")
print(cm)

print("\nOrdre des classes :", model_dt_final.classes_)

# %%
from sklearn.ensemble import RandomForestClassifier

model_rf_final = RandomForestClassifier(random_state=42)
model_rf_final.fit(X_train_final, y_train_final)

print("Modèle Random Forest entraîné !")

# %%
y_pred_rf_final = model_rf_final.predict(X_test_final)

comparaison_rf = pd.DataFrame({'Vraie valeur': y_test_final.values, 'Prédiction': y_pred_rf_final})
print(comparaison_rf.head(10))

# %%
accuracy_rf = accuracy_score(y_test_final, y_pred_rf_final)
print("Accuracy (Random Forest, avec ID + timestamp) :", accuracy_rf)

print("\nRapport détaillé par classe (Random Forest) :")
print(classification_report(y_test_final, y_pred_rf_final))

# %%
cm_rf = confusion_matrix(y_test_final, y_pred_rf_final)
print("Confusion Matrix (Random Forest) :")
print(cm_rf)

print("\nOrdre des classes :", model_rf_final.classes_)

# %%
importances = pd.DataFrame({
    'feature': feature_cols,
    'importance': model_rf_final.feature_importances_
}).sort_values('importance', ascending=False)

print(importances)

# %%
# ===================================================================
# NOUVEAU (suite demandée) : on retire arbitration_id_encoded des features,
# on garde timestamp + data0..data7, et on équilibre le train en réduisant DoS.
# On refait exactement les mêmes étapes qu'au-dessus (entraînement + test).
# ===================================================================

feature_cols = ['timestamp', 'data0', 'data1', 'data2', 'data3', 'data4', 'data5', 'data6', 'data7']

X = df[feature_cols]
y = df['Attack_Type']

print(X.head())
print(y.head())
print(y.value_counts())

# %%
# On réutilise train_df / test_df déjà calculés par le split temporel ci-dessus.
# Équilibrage : on réduit DoS uniquement dans le train, le test ne bouge pas.
from sklearn.utils import resample

target_size = train_df['Attack_Type'].value_counts().drop('DoS').max()
print("Taille cible pour DoS dans le train :", target_size)

dos_train = train_df[train_df['Attack_Type'] == 'DoS']
other_train = train_df[train_df['Attack_Type'] != 'DoS']

dos_train_downsampled = resample(
    dos_train, replace=False, n_samples=target_size, random_state=42
)

train_df_balanced = pd.concat([dos_train_downsampled, other_train]).sort_values('timestamp').reset_index(drop=True)

print("\nRépartition train (après équilibrage) :")
print(train_df_balanced['Attack_Type'].value_counts())

# %%
X_train_final = train_df_balanced[feature_cols]
y_train_final = train_df_balanced['Attack_Type']
X_test_final = test_df[feature_cols]
y_test_final = test_df['Attack_Type']

print("X_train_final :", X_train_final.shape)
print("X_test_final :", X_test_final.shape)
print(y_train_final.value_counts())
print(y_test_final.value_counts())

# %%
model_dt_final = DecisionTreeClassifier(random_state=42)
model_dt_final.fit(X_train_final, y_train_final)

y_pred_dt_final = model_dt_final.predict(X_test_final)

accuracy_final = accuracy_score(y_test_final, y_pred_dt_final)
print("Accuracy (sans ID, timestamp + data, équilibré) :", accuracy_final)

print("\nRapport détaillé par classe :")
print(classification_report(y_test_final, y_pred_dt_final))

# %%
cm = confusion_matrix(y_test_final, y_pred_dt_final)
print("Confusion Matrix (Decision Tree) :")
print(cm)

print("\nOrdre des classes :", model_dt_final.classes_)

# %%
model_rf_final = RandomForestClassifier(random_state=42)
model_rf_final.fit(X_train_final, y_train_final)

print("Modèle Random Forest entraîné !")

# %%
y_pred_rf_final = model_rf_final.predict(X_test_final)

comparaison_rf = pd.DataFrame({'Vraie valeur': y_test_final.values, 'Prédiction': y_pred_rf_final})
print(comparaison_rf.head(10))

# %%
accuracy_rf = accuracy_score(y_test_final, y_pred_rf_final)
print("Accuracy (Random Forest, sans ID, équilibré) :", accuracy_rf)

print("\nRapport détaillé par classe (Random Forest) :")
print(classification_report(y_test_final, y_pred_rf_final))

# %%
cm_rf = confusion_matrix(y_test_final, y_pred_rf_final)
print("Confusion Matrix (Random Forest) :")
print(cm_rf)

print("\nOrdre des classes :", model_rf_final.classes_)

# %%
importances = pd.DataFrame({
    'feature': feature_cols,
    'importance': model_rf_final.feature_importances_
}).sort_values('importance', ascending=False)

print(importances)