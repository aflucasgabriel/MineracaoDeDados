import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix
)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
plt.rcParams['figure.dpi'] = 300

# 1. Carregar base pré-processada (garantindo ordem cronológica)
df = pd.read_csv('brasileirao_processado.csv')
df['data_dt'] = pd.to_datetime(df['data_dt'])
df = df.sort_values(['data_dt', 'hora', 'ID']).reset_index(drop=True)

# 2. Seleção das variáveis preditoras (geográficas, desgaste, descanso e momento técnico)
features = [
    'distancia_km', 'mesmo_estado', 'mesma_regiao',
    'km_acum_3j_mandante', 'km_acum_3j_visitante',
    'km_total_recente_visitante', 'diff_km_acum_3j',
    'dias_descanso_mandante', 'dias_descanso_visitante', 'diff_descanso',
    'pts_5j_mandante', 'pts_5j_visitante', 'diff_pts_5j',
    'sg_5j_mandante', 'sg_5j_visitante', 'diff_sg_5j'
]

# 3. Divisão Temporal Rigorosa (Treino: 2003–2021 | Teste: 2022–2025)
train = df[df['ano'] <= 2021]
test = df[df['ano'] >= 2022]

X_train, y_train = train[features], train['resultado']
X_test, y_test = test[features], test['resultado']

print(f"Conjunto de Treino (2003-2021): {len(train)} partidas")
print(f"Conjunto de Teste  (2022-2025): {len(test)} partidas\n")

# Validação cruzada respeitando a ordem temporal
tscv = TimeSeriesSplit(n_splits=3)

# 4. Definição dos Modelos e Grades de Hiperparâmetros
modelos = {
    'Regressão Logística': (
        Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(max_iter=1000, random_state=42))
        ]),
        {'clf__C': [0.01, 0.1, 1.0, 10.0]}
    ),
    'Random Forest': (
        RandomForestClassifier(random_state=42),
        {
            'n_estimators': [100, 200],
            'max_depth': [5, 8, 12],
            'min_samples_leaf': [5, 15]
        }
    ),
    'Gradient Boosting': (
        GradientBoostingClassifier(random_state=42),
        {
            'n_estimators': [100, 150],
            'max_depth': [3, 4],
            'learning_rate': [0.03, 0.08]
        }
    )
}

resultados = []
melhores_modelos = {}

for nome, (estimador, param_grid) in modelos.items():
    grid = GridSearchCV(
        estimator=estimador,
        param_grid=param_grid,
        cv=tscv,
        scoring='f1_weighted',
        n_jobs=-1
    )
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    melhores_modelos[nome] = best_model

    y_pred = best_model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1_w = f1_score(y_test, y_pred, average='weighted')
    f1_m = f1_score(y_test, y_pred, average='macro')

    resultados.append({
        'Modelo': nome,
        'Melhores Hiperparâmetros': str(grid.best_params_),
        'Acurácia (%)': round(acc * 100, 2),
        'F1-Score (Weighted)': round(f1_w, 4),
        'F1-Score (Macro)': round(f1_m, 4)
    })

    print(f"=== {nome} ===")
    print("Melhores hiperparâmetros:", grid.best_params_)
    print(classification_report(
        y_test, y_pred,
        target_names=['Vitória Visitante (0)', 'Empate (1)', 'Vitória Mandante (2)'],
        zero_division=0
    ))

df_resultados = pd.DataFrame(resultados)
print("\n=== TABELA COMPARATIVA FINAL (TESTE 2022–2025) ===")
print(df_resultados.to_string(index=False))

# --- FIGURA 5: Matrizes de Confusão Comparativas ---
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
classes_labels = ['Visitante', 'Empate', 'Mandante']

for ax, (nome, modelo) in zip(axes, melhores_modelos.items()):
    cm = confusion_matrix(y_test, modelo.predict(X_test))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues', cbar=False,
        xticklabels=classes_labels, yticklabels=classes_labels, ax=ax
    )
    ax.set_title(nome)
    ax.set_xlabel('Classe Predita')
    ax.set_ylabel('Classe Real')

plt.tight_layout()
plt.savefig('fig5_matriz_confusao.png', dpi=300)
plt.close()

# --- FIGURA 6: Importância dos Atributos (Random Forest vs. Gradient Boosting) ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

for ax, nome in zip(axes, ['Random Forest', 'Gradient Boosting']):
    imp = pd.Series(
        melhores_modelos[nome].feature_importances_ * 100,
        index=features
    ).sort_values(ascending=True)
    imp.plot(kind='barh', color='#2b5c8f', ax=ax)
    ax.set_title(f'Importância dos Atributos — {nome}')
    ax.set_xlabel('Importância Relativa (%)')

plt.tight_layout()
plt.savefig('fig6_importancia_features.png', dpi=300)
plt.close()

print("\nGráficos salvos: fig5_matriz_confusao.png e fig6_importancia_features.png")