# Análise do Campeonato Brasileiro

Projeto de mineração de dados sobre partidas do Campeonato Brasileiro, com análise de viagens e desempenho recente dos clubes, visualizações e classificação dos resultados.

## Dados

- `campeonato-brasileiro-full.csv`: dados de partidas usados como entrada.
- `analiseBrasileirao.py`: prepara os dados e calcula atributos como distância entre cidades, descanso e desempenho recente.
- `visualizacaoBrasileirao.py`: gera gráficos exploratórios.
- `classificacao_brasileirao.py`: compara Regressão Logística, Random Forest e Gradient Boosting.

A classificação prevê vitória visitante, empate ou vitória mandante. Usa partidas de 2003–2021 para treino e 2022–2025 para teste, com busca de hiperparâmetros e validação temporal.

## Como executar

Instale as dependências:

```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn
```

Na pasta do projeto, execute:

```bash
python analiseBrasileirao.py
python visualizacaoBrasileirao.py
python classificacao_brasileirao.py
```

O pré-processamento deve ser executado antes da visualização e da classificação, pois gera os CSVs processados usados por esses scripts.

## Saídas principais

- `brasileirao_processado.csv` e `brasileirao_historico_clubes.csv`: dados preparados.
- `fig1_histogramas.png` a `fig4_scatter_desgaste.png`: gráficos exploratórios.
- `resultados_classificacao_brasileirao.csv` e `relatorio_classificacao_brasileirao.txt`: comparação e métricas dos modelos.
- `grafico_metricas_modelos.png`, `grafico_f1_por_classe.png` e `matrizes_confusao_modelos.png`: gráficos da classificação.
