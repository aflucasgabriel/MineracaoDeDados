import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
plt.rcParams['figure.dpi'] = 300

df = pd.read_csv('brasileirao_processado.csv')
long_df = pd.read_csv('brasileirao_historico_clubes.csv')


fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

sns.histplot(df['distancia_km'], bins=30, kde=True, color='#1f77b4', ax=axes[0])
axes[0].axvline(df['distancia_km'].mean(), color='red', linestyle='--', label=f"Média: {df['distancia_km'].mean():.0f} km")
axes[0].axvline(df['distancia_km'].median(), color='green', linestyle=':', label=f"Mediana: {df['distancia_km'].median():.0f} km")
axes[0].set_title('Distribuição da Distância Geodésica (Ida)')
axes[0].set_xlabel('Distância entre Cidades-Sede (km)')
axes[0].set_ylabel('Frequência de Partidas')
axes[0].legend()

sns.histplot(df['dias_descanso_visitante'], bins=25, kde=False, color='#ff7f0e', ax=axes[1])
axes[1].axvline(df['dias_descanso_visitante'].median(), color='black', linestyle='--', label=f"Mediana: {df['dias_descanso_visitante'].median():.0f} dias")
axes[1].set_title('Distribuição dos Dias de Descanso (Visitante)')
axes[1].set_xlabel('Dias desde a Partida Anterior')
axes[1].set_ylabel('Frequência de Partidas')
axes[1].legend()

plt.tight_layout()
plt.savefig('fig1_histogramas.png', dpi=300)
plt.close()


fig, axes = plt.subplots(1, 2, figsize=(13, 5))

km_anual = long_df.groupby(['regiao', 'clube', 'ano'])['km_viagem_jogo'].sum().reset_index()
ordem_regioes = ['Norte', 'Nordeste', 'Centro-Oeste', 'Sul', 'Sudeste']
sns.boxplot(data=km_anual, x='regiao', y='km_viagem_jogo', order=ordem_regioes, palette='Set2', ax=axes[0])
axes[0].set_title('Quilometragem Anual Percorrida por Clube (Ida)')
axes[0].set_xlabel('Macrorregião do Clube')
axes[0].set_ylabel('Distância Anual Acumulada (km)')

mapa_res = {2: 'Vitória Mandante', 1: 'Empate', 0: 'Vitória Visitante'}
df['resultado_label'] = df['resultado'].map(mapa_res)
sns.boxplot(data=df, x='resultado_label', y='km_total_recente_visitante',
            order=['Vitória Mandante', 'Empate', 'Vitória Visitante'], palette='Blues', ax=axes[1])
axes[1].set_title('Deslocamento Recente do Visitante vs. Resultado')
axes[1].set_xlabel('Desfecho da Partida')
axes[1].set_ylabel('Km Acumulado (3 Jogos + Viagem Atual)')

plt.tight_layout()
plt.savefig('fig2_boxplots.png', dpi=300)
plt.close()


bins = [-1, 1, 500, 1200, 2000, 4000]
labels = ['0 km\n(Local)', '1–500 km', '501–1.200 km', '1.201–2.000 km', '> 2.000 km']
df['faixa_distancia'] = pd.cut(df['distancia_km'], bins=bins, labels=labels)

tabela_pct = pd.crosstab(df['faixa_distancia'], df['resultado_label'], normalize='index') * 100
tabela_pct = tabela_pct[['Vitória Mandante', 'Empate', 'Vitória Visitante']]

ax = tabela_pct.plot(kind='bar', figsize=(10, 5), color=['#2ca02c', '#7f7f7f', '#d62728'], width=0.75)
plt.title('Impacto da Distância Geográfica no Resultado das Partidas (2003–2025)')
plt.xlabel('Faixa de Distância Percorrida pelo Visitante')
plt.ylabel('Percentual de Partidas (%)')
plt.xticks(rotation=0)
plt.ylim(0, 62)
plt.legend(title='Resultado')

for container in ax.containers:
    ax.bar_label(container, fmt='%.1f%%', fontsize=8.5, padding=2)

plt.tight_layout()
plt.savefig('fig3_resultados_por_distancia.png', dpi=300)
plt.close()

amostra = df.sample(n=1500, random_state=42)
plt.figure(figsize=(9, 5))
sns.scatterplot(
    data=amostra,
    x='km_total_recente_visitante',
    y='pts_5j_visitante',
    hue='resultado_label',
    alpha=0.65,
    palette={'Vitória Mandante': '#2ca02c', 'Empate': '#7f7f7f', 'Vitória Visitante': '#d62728'}
)
plt.title('Relação entre Deslocamento Recente e Média de Pontos do Visitante')
plt.xlabel('Deslocamento Recente do Visitante (km nos últimos 3 jogos + atual)')
plt.ylabel('Média de Pontos nos Últimos 5 Jogos (Visitante)')
plt.legend(title='Desfecho da Partida')
plt.tight_layout()
plt.savefig('fig4_scatter_desgaste.png', dpi=300)
plt.close()

print("Gráficos salvos com sucesso: fig1_histogramas.png, fig2_boxplots.png, fig3_resultados_por_distancia.png, fig4_scatter_desgaste.png")