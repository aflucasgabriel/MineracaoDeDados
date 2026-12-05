import pandas as pd
import numpy as np

df = pd.read_csv('campeonato-brasileiro-full.csv')
df['data_dt'] = pd.to_datetime(df['data'], format='%d/%m/%Y')
df['ano'] = df['data_dt'].dt.year
df = df.sort_values(['data_dt', 'hora', 'ID']).reset_index(drop=True)


colunas_utilizadas = [
    'ID', 'rodata', 'data', 'data_dt', 'ano', 'hora',
    'mandante', 'visitante', 'vencedor',
    'mandante_Placar', 'visitante_Placar',
    'mandante_Estado', 'visitante_Estado'
]
df = df[colunas_utilizadas].copy()

cidades_clubes = {
    'America-MG': (-19.9167, -43.9345, 'Sudeste'),
    'America-RN': (-5.7945, -35.2110, 'Nordeste'),
    'Athletico-PR': (-25.4284, -49.2733, 'Sul'),
    'Atletico-GO': (-16.6869, -49.2648, 'Centro-Oeste'),
    'Atletico-MG': (-19.9167, -43.9345, 'Sudeste'),
    'Avai': (-27.5954, -48.5480, 'Sul'),
    'Bahia': (-12.9714, -38.5014, 'Nordeste'),
    'Barueri': (-23.5112, -46.8765, 'Sudeste'),
    'Botafogo-RJ': (-22.9068, -43.1729, 'Sudeste'),
    'Bragantino': (-22.9527, -46.5419, 'Sudeste'),
    'Brasiliense': (-15.8333, -48.0561, 'Centro-Oeste'),
    'CSA': (-9.6658, -35.7353, 'Nordeste'),
    'Ceara': (-3.7172, -38.5433, 'Nordeste'),
    'Chapecoense': (-27.1004, -52.6152, 'Sul'),
    'Corinthians': (-23.5505, -46.6333, 'Sudeste'),
    'Coritiba': (-25.4284, -49.2733, 'Sul'),
    'Criciuma': (-28.6775, -49.3697, 'Sul'),
    'Cruzeiro': (-19.9167, -43.9345, 'Sudeste'),
    'Cuiaba': (-15.6014, -56.0979, 'Centro-Oeste'),
    'Figueirense': (-27.5954, -48.5480, 'Sul'),
    'Flamengo': (-22.9068, -43.1729, 'Sudeste'),
    'Fluminense': (-22.9068, -43.1729, 'Sudeste'),
    'Fortaleza': (-3.7172, -38.5433, 'Nordeste'),
    'Goias': (-16.6869, -49.2648, 'Centro-Oeste'),
    'Gremio': (-30.0346, -51.2177, 'Sul'),
    'Gremio Prudente': (-22.1207, -51.3925, 'Sudeste'),
    'Guarani': (-22.9099, -47.0626, 'Sudeste'),
    'Internacional': (-30.0346, -51.2177, 'Sul'),
    'Ipatinga': (-19.4683, -42.5367, 'Sudeste'),
    'Joinville': (-26.3044, -48.8487, 'Sul'),
    'Juventude': (-29.1678, -51.1794, 'Sul'),
    'Mirassol': (-20.8197, -49.5211, 'Sudeste'),
    'Nautico': (-8.0476, -34.8770, 'Nordeste'),
    'Palmeiras': (-23.5505, -46.6333, 'Sudeste'),
    'Parana': (-25.4284, -49.2733, 'Sul'),
    'Paysandu': (-1.4558, -48.4902, 'Norte'),
    'Ponte Preta': (-22.9099, -47.0626, 'Sudeste'),
    'Portuguesa': (-23.5505, -46.6333, 'Sudeste'),
    'Santa Cruz': (-8.0476, -34.8770, 'Nordeste'),
    'Santo Andre': (-23.6639, -46.5383, 'Sudeste'),
    'Santos': (-23.9608, -46.3336, 'Sudeste'),
    'Sao Caetano': (-23.6231, -46.5512, 'Sudeste'),
    'Sao Paulo': (-23.5505, -46.6333, 'Sudeste'),
    'Sport': (-8.0476, -34.8770, 'Nordeste'),
    'Vasco': (-22.9068, -43.1729, 'Sudeste'),
    'Vitoria': (-12.9714, -38.5014, 'Nordeste')
}

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0  
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0)**2
    return 2 * R * np.arcsin(np.sqrt(a))

df['lat_m'] = df['mandante'].map(lambda c: cidades_clubes[c][0])
df['lon_m'] = df['mandante'].map(lambda c: cidades_clubes[c][1])
df['regiao_m'] = df['mandante'].map(lambda c: cidades_clubes[c][2])

df['lat_v'] = df['visitante'].map(lambda c: cidades_clubes[c][0])
df['lon_v'] = df['visitante'].map(lambda c: cidades_clubes[c][1])
df['regiao_v'] = df['visitante'].map(lambda c: cidades_clubes[c][2])

df['distancia_km'] = haversine_km(df['lat_m'], df['lon_m'], df['lat_v'], df['lon_v'])
df['mesmo_estado'] = (df['mandante_Estado'] == df['visitante_Estado']).astype(int)
df['mesma_regiao'] = (df['regiao_m'] == df['regiao_v']).astype(int)

home_df = pd.DataFrame({
    'match_idx': df.index,
    'data_dt': df['data_dt'],
    'ano': df['ano'],
    'clube': df['mandante'],
    'regiao': df['regiao_m'],
    'mando': 1,
    'km_viagem_jogo': 0.0,
    'pontos': np.where(df['mandante_Placar'] > df['visitante_Placar'], 3,
              np.where(df['mandante_Placar'] == df['visitante_Placar'], 1, 0)),
    'saldo_gols': df['mandante_Placar'] - df['visitante_Placar']
})

away_df = pd.DataFrame({
    'match_idx': df.index,
    'data_dt': df['data_dt'],
    'ano': df['ano'],
    'clube': df['visitante'],
    'regiao': df['regiao_v'],
    'mando': 0,
    'km_viagem_jogo': df['distancia_km'],
    'pontos': np.where(df['visitante_Placar'] > df['mandante_Placar'], 3,
              np.where(df['visitante_Placar'] == df['mandante_Placar'], 1, 0)),
    'saldo_gols': df['visitante_Placar'] - df['mandante_Placar']
})

long_df = (
    pd.concat([home_df, away_df], ignore_index=True)
    .sort_values(['clube', 'data_dt', 'match_idx'])
    .reset_index(drop=True)
)


long_df['dias_descanso'] = long_df.groupby('clube')['data_dt'].diff().dt.days.clip(upper=30).fillna(14)


long_df['km_acum_3j'] = (
    long_df.groupby('clube')['km_viagem_jogo']
    .transform(lambda s: s.shift(1).rolling(3, min_periods=1).sum())
    .fillna(0.0)
)


long_df['pts_5j'] = (
    long_df.groupby('clube')['pontos']
    .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    .fillna(1.33)
)

long_df['sg_5j'] = (
    long_df.groupby('clube')['saldo_gols']
    .transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    .fillna(0.0)
)


m_feats = long_df[long_df['mando'] == 1].set_index('match_idx')[['dias_descanso', 'km_acum_3j', 'pts_5j', 'sg_5j']]
v_feats = long_df[long_df['mando'] == 0].set_index('match_idx')[['dias_descanso', 'km_acum_3j', 'pts_5j', 'sg_5j']]

df = df.join(m_feats.add_suffix('_mandante')).join(v_feats.add_suffix('_visitante'))


df['km_total_recente_visitante'] = df['km_acum_3j_visitante'] + df['distancia_km']
df['diff_km_acum_3j'] = df['km_total_recente_visitante'] - df['km_acum_3j_mandante']
df['diff_descanso'] = df['dias_descanso_mandante'] - df['dias_descanso_visitante']
df['diff_pts_5j'] = df['pts_5j_mandante'] - df['pts_5j_visitante']
df['diff_sg_5j'] = df['sg_5j_mandante'] - df['sg_5j_visitante']


df['resultado'] = np.where(df['vencedor'] == df['mandante'], 2,
                  np.where(df['vencedor'] == '-', 1, 0))


df.to_csv('brasileirao_processado.csv', index=False)
long_df.to_csv('brasileirao_historico_clubes.csv', index=False)

print("Pré-processamento concluído com sucesso!")
print("Shape final:", df.shape)
print("\nEstatísticas descritivas principais:")
print(df[['distancia_km', 'km_total_recente_visitante', 'dias_descanso_mandante',
          'dias_descanso_visitante', 'pts_5j_mandante', 'pts_5j_visitante']].describe().round(2))