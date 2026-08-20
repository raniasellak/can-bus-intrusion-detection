

# %%
# On importe pandas, la librairie qui permet de lire et manipuler des tableaux de données
import pandas as pd
 
# %%
# On charge le fichier CSV dans une variable "df" (df = DataFrame = tableau de données)
df = pd.read_csv('GEM_Attack_Scenario_Labeled_Clean.csv')
 
# %%
# On affiche les 5 premières lignes pour voir à quoi ressemble le tableau
print(df.head())
 
# %%
# On affiche le nombre de lignes et de colonnes : (lignes, colonnes)
print(df.shape)
 
# %%
# On affiche le nom de toutes les colonnes
print(df.columns.tolist())
 
# %%
# On affiche le type de chaque colonne (nombre, texte, etc.)
print(df.dtypes)
 
# %%
# Liste des colonnes qui contiennent des octets en hexadécimal (ex: "5B", "FF")
hex_cols = ['data0', 'data1', 'data2', 'data3', 'data4', 'data5', 'data6', 'data7']
 
# Pour chaque colonne, on convertit chaque valeur hexadécimale en entier
# int(x, 16) veut dire "lis ce texte x comme un nombre en base 16 (hexadécimal)"
for col in hex_cols:
    df[col] = df[col].apply(lambda x: int(x, 16))
 
# On vérifie que la conversion a marché
print(df[hex_cols].head())
print(df[hex_cols].dtypes)
 
# %%
# On encode arbitration_id (texte hex) en nombre (0 à 13)
from sklearn.preprocessing import LabelEncoder
 
le = LabelEncoder()
df['arbitration_id_encoded'] = le.fit_transform(df['arbitration_id'])
 
print(df[['arbitration_id', 'arbitration_id_encoded']].drop_duplicates())
 
# %%
# On définit les colonnes à utiliser comme features (X)
feature_cols = ['arbitration_id_encoded', 'data0', 'data1', 'data2', 'data3', 'data4', 'data5', 'data6', 'data7']
 
X = df[feature_cols]
y = df['Attack_Type']
 
print(X.head())
print(y.head())
print(y.value_counts())
 
# %%
from sklearn.model_selection import train_test_split
 
# On sépare les données : 80% pour entraîner le modèle, 20% pour le tester
# stratify=y garantit que chaque classe (DoS, Normal, Brake, Steering) garde les mêmes proportions dans les deux groupes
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
 
# On crée le modèle (pas encore entraîné)
model_dt = DecisionTreeClassifier(random_state=42)
 
# On entraîne le modèle : il apprend le lien entre X_train et y_train
model_dt.fit(X_train, y_train)
 
print("Modèle Decision Tree entraîné !")
 
# %%
# Le modèle prédit Attack_Type pour les exemples qu'il n'a jamais vus
y_pred_dt = model_dt.predict(X_test)
 
# On compare quelques vraies valeurs vs prédictions
comparaison = pd.DataFrame({'Vraie valeur': y_test.values, 'Prédiction': y_pred_dt})
print(comparaison.head(10))
 
# %%
from sklearn.metrics import accuracy_score, classification_report
 
accuracy = accuracy_score(y_test, y_pred_dt)
print("Accuracy globale :", accuracy)
 
print("\nRapport détaillé par classe :")
print(classification_report(y_test, y_pred_dt))
 
# %%
# Combien de combinaisons uniques de features existe-t-il au total ?
print("Lignes uniques dans X :", X.drop_duplicates().shape[0], "sur", X.shape[0])
 
# %%
# On transforme chaque ligne de X_train et X_test en "signature" unique pour comparer sans dupliquer
train_signatures = set(map(tuple, X_train.values))
test_signatures = list(map(tuple, X_test.values))
 
nb_fuite = sum(1 for sig in test_signatures if sig in train_signatures)
print("Lignes de X_test dont la combinaison existe déjà dans X_train :", nb_fuite, "sur", len(test_signatures))
print("Pourcentage de fuite :", round(100 * nb_fuite / len(test_signatures), 2), "%")
 
# %%
# Split temporel PAR CLASSE : pour chaque type (DoS, Normal, Brake, Steering),
# on garde les 80% premiers messages (dans le temps) en train, les 20% derniers en test.
# Ça évite la fuite ET garde toutes les classes représentées dans le test.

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
print("Accuracy (split propre) :", accuracy_final)

print("\nRapport détaillé par classe :")
print(classification_report(y_test_final, y_pred_dt_final))


# %%
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test_final, y_pred_dt_final)
print("Confusion Matrix (Decision Tree) :")
print(cm)

# Pour voir les labels associés aux lignes/colonnes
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
print("Accuracy (Random Forest) :", accuracy_rf)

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