"""
=============================================================================
NOTEBOOK 01 - ANÁLISE EXPLORATÓRIA DE DADOS (EDA)
Projeto: Score de Risco de Clientes para PLD
=============================================================================

Este script gera todas as análises e visualizações do EDA.
Para usar como notebook Jupyter, basta copiar cada seção para uma célula.

Estrutura:
  1. Carregamento e visão geral dos dados
  2. Análise do perfil cadastral
  3. Análise transacional comparativa
  4. Indicadores de alerta PLD
  5. Análise de correlações
  6. Análise temporal
  7. Análise de alertas históricos
  8. Resumo dos insights para modelagem
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings('ignore')

# Configurações visuais
plt.rcParams.update({
    'figure.figsize': (14, 6),
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.titleweight': 'bold',
    'axes.labelsize': 11,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.grid': True,
    'grid.alpha': 0.3
})

COLORS = {
    'normal': '#2196F3',
    'suspeito': '#F44336',
    'accent': '#FF9800',
    'neutral': '#607D8B'
}

output_dir = "eda_outputs"
import os
os.makedirs(output_dir, exist_ok=True)

# =============================================================================
# 1. CARREGAMENTO E VISÃO GERAL DOS DADOS
# =============================================================================
print("=" * 70)
print("1. CARREGAMENTO E VISÃO GERAL")
print("=" * 70)

df = pd.read_csv("data/raw/base_completa.csv")
df_transacoes = pd.read_csv("data/raw/transacoes_individuais.csv")
df_alertas = pd.read_csv("data/raw/alertas_historicos.csv")

print(f"\n📊 Dimensões:")
print(f"   Base completa:  {df.shape[0]:,} clientes × {df.shape[1]} variáveis")
print(f"   Transações:     {df_transacoes.shape[0]:,} registros")
print(f"   Alertas:        {df_alertas.shape[0]:,} registros")

print(f"\n📋 Variáveis disponíveis na base completa:")
for i, col in enumerate(df.columns):
    tipo = df[col].dtype
    nulos = df[col].isnull().sum()
    print(f"   {i+1:2d}. {col:<35s} | tipo: {str(tipo):<10s} | nulos: {nulos}")

print(f"\n📈 Distribuição do target (is_suspeito):")
contagem = df['is_suspeito'].value_counts()
print(f"   Normal:    {contagem[False]:,} ({contagem[False]/len(df)*100:.1f}%)")
print(f"   Suspeito:  {contagem[True]:,} ({contagem[True]/len(df)*100:.1f}%)")
print(f"   Razão de desbalanceamento: 1:{contagem[False]//contagem[True]}")

print("\n📊 Estatísticas descritivas (variáveis numéricas):")
print(df.describe().round(2).to_string())


# =============================================================================
# 2. ANÁLISE DO PERFIL CADASTRAL
# =============================================================================
print("\n" + "=" * 70)
print("2. ANÁLISE DO PERFIL CADASTRAL")
print("=" * 70)

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle("Perfil Cadastral: Normais vs Suspeitos", fontsize=16, fontweight='bold', y=1.02)

# 2.1 Tipo de pessoa
ax = axes[0, 0]
data_tipo = df.groupby(['tipo_pessoa', 'is_suspeito']).size().unstack(fill_value=0)
data_tipo_pct = data_tipo.div(data_tipo.sum(axis=0), axis=1) * 100
data_tipo_pct.columns = ['Normal', 'Suspeito']
data_tipo_pct.plot(kind='bar', ax=ax, color=[COLORS['normal'], COLORS['suspeito']], edgecolor='white')
ax.set_title("Tipo de Pessoa")
ax.set_ylabel("% do grupo")
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
ax.legend(title="Classe")
for container in ax.containers:
    ax.bar_label(container, fmt='%.1f%%', fontsize=9)

# 2.2 Idade da conta
ax = axes[0, 1]
for label, grupo in df.groupby('is_suspeito'):
    nome = 'Suspeito' if label else 'Normal'
    cor = COLORS['suspeito'] if label else COLORS['normal']
    ax.hist(grupo['idade_conta_meses'], bins=50, alpha=0.6, label=nome, color=cor, density=True)
ax.set_title("Idade da Conta (meses)")
ax.set_xlabel("Meses")
ax.set_ylabel("Densidade")
ax.legend()

# 2.3 PEP
ax = axes[0, 2]
pep_rates = df.groupby('is_suspeito')['is_pep'].mean() * 100
bars = ax.bar(['Normal', 'Suspeito'], pep_rates.values,
              color=[COLORS['normal'], COLORS['suspeito']], edgecolor='white')
ax.set_title("% de Clientes PEP")
ax.set_ylabel("% PEP")
for bar, val in zip(bars, pep_rates.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f'{val:.1f}%', ha='center', fontweight='bold')

# 2.4 Setor de atuação (top 10 suspeitos)
ax = axes[1, 0]
setor_susp = df[df['is_suspeito']]['setor_atuacao'].value_counts().head(10)
setor_norm = df[~df['is_suspeito']]['setor_atuacao'].value_counts()
# Taxa de suspeição por setor
taxa_setor = df.groupby('setor_atuacao')['is_suspeito'].mean().sort_values(ascending=True) * 100
taxa_setor.plot(kind='barh', ax=ax, color=[COLORS['suspeito'] if v > 10 else COLORS['neutral'] for v in taxa_setor.values])
ax.set_title("Taxa de Suspeição por Setor")
ax.set_xlabel("% suspeitos no setor")
ax.axvline(x=8, color='red', linestyle='--', alpha=0.5, label='Média geral (8%)')
ax.legend()

# 2.5 Renda declarada
ax = axes[1, 1]
for label, grupo in df.groupby('is_suspeito'):
    nome = 'Suspeito' if label else 'Normal'
    cor = COLORS['suspeito'] if label else COLORS['normal']
    ax.hist(np.log10(grupo['renda_declarada'] + 1), bins=50, alpha=0.6,
            label=nome, color=cor, density=True)
ax.set_title("Renda Declarada (log10)")
ax.set_xlabel("log10(Renda)")
ax.set_ylabel("Densidade")
ax.legend()

# 2.6 Alterações cadastrais
ax = axes[1, 2]
alt_data = [df[~df['is_suspeito']]['alteracoes_cadastrais_6m'],
            df[df['is_suspeito']]['alteracoes_cadastrais_6m']]
bp = ax.boxplot(alt_data, labels=['Normal', 'Suspeito'], patch_artist=True,
                boxprops=dict(alpha=0.7))
bp['boxes'][0].set_facecolor(COLORS['normal'])
bp['boxes'][1].set_facecolor(COLORS['suspeito'])
ax.set_title("Alterações Cadastrais (6 meses)")
ax.set_ylabel("Quantidade")

plt.tight_layout()
plt.savefig(f"{output_dir}/01_perfil_cadastral.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Gráfico salvo: 01_perfil_cadastral.png")

# Insights cadastrais
print("\n🔍 INSIGHTS CADASTRAIS:")
pj_susp = df[df['is_suspeito']]['tipo_pessoa'].value_counts(normalize=True)['PJ'] * 100
pj_norm = df[~df['is_suspeito']]['tipo_pessoa'].value_counts(normalize=True)['PJ'] * 100
print(f"   • PJ entre suspeitos: {pj_susp:.1f}% vs {pj_norm:.1f}% entre normais")
print(f"   • Idade média da conta - Suspeitos: {df[df['is_suspeito']]['idade_conta_meses'].mean():.0f} meses vs Normais: {df[~df['is_suspeito']]['idade_conta_meses'].mean():.0f} meses")
print(f"   • PEP entre suspeitos: {df[df['is_suspeito']]['is_pep'].mean()*100:.1f}% vs {df[~df['is_suspeito']]['is_pep'].mean()*100:.1f}% entre normais")
print(f"   • Alterações cadastrais médias - Suspeitos: {df[df['is_suspeito']]['alteracoes_cadastrais_6m'].mean():.1f} vs Normais: {df[~df['is_suspeito']]['alteracoes_cadastrais_6m'].mean():.1f}")


# =============================================================================
# 3. ANÁLISE TRANSACIONAL COMPARATIVA
# =============================================================================
print("\n" + "=" * 70)
print("3. ANÁLISE TRANSACIONAL COMPARATIVA")
print("=" * 70)

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle("Perfil Transacional: Normais vs Suspeitos", fontsize=16, fontweight='bold', y=1.02)

# 3.1 Volume total 6m (log)
ax = axes[0, 0]
for label, grupo in df.groupby('is_suspeito'):
    nome = 'Suspeito' if label else 'Normal'
    cor = COLORS['suspeito'] if label else COLORS['normal']
    ax.hist(np.log10(grupo['volume_total_6m'] + 1), bins=50, alpha=0.6,
            label=nome, color=cor, density=True)
ax.set_title("Volume Total 6 Meses (log10)")
ax.set_xlabel("log10(Volume)")
ax.set_ylabel("Densidade")
ax.legend()

# 3.2 Razão volume/renda
ax = axes[0, 1]
for label, grupo in df.groupby('is_suspeito'):
    nome = 'Suspeito' if label else 'Normal'
    cor = COLORS['suspeito'] if label else COLORS['normal']
    dados = grupo['razao_volume_renda'].clip(upper=grupo['razao_volume_renda'].quantile(0.95))
    ax.hist(dados, bins=50, alpha=0.6, label=nome, color=cor, density=True)
ax.set_title("Razão Volume/Renda")
ax.set_xlabel("Volume 6m / (Renda × 6)")
ax.set_ylabel("Densidade")
ax.axvline(x=2, color='red', linestyle='--', alpha=0.7, label='Limiar = 2x')
ax.legend()

# 3.3 % em espécie
ax = axes[0, 2]
for label, grupo in df.groupby('is_suspeito'):
    nome = 'Suspeito' if label else 'Normal'
    cor = COLORS['suspeito'] if label else COLORS['normal']
    ax.hist(grupo['pct_especie'] * 100, bins=50, alpha=0.6, label=nome, color=cor, density=True)
ax.set_title("% Transações em Espécie")
ax.set_xlabel("% em Espécie")
ax.set_ylabel("Densidade")
ax.legend()

# 3.4 Quantidade de transações
ax = axes[1, 0]
for label, grupo in df.groupby('is_suspeito'):
    nome = 'Suspeito' if label else 'Normal'
    cor = COLORS['suspeito'] if label else COLORS['normal']
    ax.hist(grupo['qtd_transacoes_6m'], bins=50, alpha=0.6, label=nome, color=cor, density=True)
ax.set_title("Quantidade de Transações (6m)")
ax.set_xlabel("Nº de transações")
ax.set_ylabel("Densidade")
ax.legend()

# 3.5 Coeficiente de variação mensal
ax = axes[1, 1]
for label, grupo in df.groupby('is_suspeito'):
    nome = 'Suspeito' if label else 'Normal'
    cor = COLORS['suspeito'] if label else COLORS['normal']
    dados = grupo['coef_variacao_mensal'].clip(upper=grupo['coef_variacao_mensal'].quantile(0.95))
    ax.hist(dados, bins=50, alpha=0.6, label=nome, color=cor, density=True)
ax.set_title("Coeficiente de Variação Mensal")
ax.set_xlabel("CV")
ax.set_ylabel("Densidade")
ax.legend()

# 3.6 Valor médio por transação (log)
ax = axes[1, 2]
for label, grupo in df.groupby('is_suspeito'):
    nome = 'Suspeito' if label else 'Normal'
    cor = COLORS['suspeito'] if label else COLORS['normal']
    ax.hist(np.log10(grupo['valor_medio_transacao'] + 1), bins=50, alpha=0.6,
            label=nome, color=cor, density=True)
ax.set_title("Valor Médio por Transação (log10)")
ax.set_xlabel("log10(Valor Médio)")
ax.set_ylabel("Densidade")
ax.legend()

plt.tight_layout()
plt.savefig(f"{output_dir}/02_perfil_transacional.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Gráfico salvo: 02_perfil_transacional.png")

# Insights transacionais
print("\n🔍 INSIGHTS TRANSACIONAIS:")
print(f"   • Volume médio mensal - Suspeitos: R$ {df[df['is_suspeito']]['volume_medio_mensal'].mean():,.0f} vs Normais: R$ {df[~df['is_suspeito']]['volume_medio_mensal'].mean():,.0f}")
print(f"   • Razão vol/renda média - Suspeitos: {df[df['is_suspeito']]['razao_volume_renda'].mean():.2f}x vs Normais: {df[~df['is_suspeito']]['razao_volume_renda'].mean():.2f}x")
print(f"   • % espécie médio - Suspeitos: {df[df['is_suspeito']]['pct_especie'].mean()*100:.1f}% vs Normais: {df[~df['is_suspeito']]['pct_especie'].mean()*100:.1f}%")
print(f"   • CV mensal médio - Suspeitos: {df[df['is_suspeito']]['coef_variacao_mensal'].mean():.3f} vs Normais: {df[~df['is_suspeito']]['coef_variacao_mensal'].mean():.3f}")


# =============================================================================
# 4. INDICADORES DE ALERTA PLD
# =============================================================================
print("\n" + "=" * 70)
print("4. INDICADORES ESPECÍFICOS DE PLD")
print("=" * 70)

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle("Indicadores de Alerta PLD", fontsize=16, fontweight='bold', y=1.02)

# 4.1 Transações próximas ao limite de reporte (structuring)
ax = axes[0, 0]
for label, grupo in df.groupby('is_suspeito'):
    nome = 'Suspeito' if label else 'Normal'
    cor = COLORS['suspeito'] if label else COLORS['normal']
    vals = grupo['qtd_perto_limite_reporte'].clip(upper=20)
    ax.hist(vals, bins=range(0, 22), alpha=0.6, label=nome, color=cor, density=True)
ax.set_title("Transações Próximas ao Limite\n(Structuring)")
ax.set_xlabel("Quantidade")
ax.set_ylabel("Densidade")
ax.legend()

# 4.2 Transações internacionais
ax = axes[0, 1]
for label, grupo in df.groupby('is_suspeito'):
    nome = 'Suspeito' if label else 'Normal'
    cor = COLORS['suspeito'] if label else COLORS['normal']
    vals = grupo['qtd_transacoes_internacionais'].clip(upper=30)
    ax.hist(vals, bins=range(0, 32), alpha=0.6, label=nome, color=cor, density=True)
ax.set_title("Transações Internacionais")
ax.set_xlabel("Quantidade")
ax.set_ylabel("Densidade")
ax.legend()

# 4.3 Destinos de alto risco
ax = axes[0, 2]
for label, grupo in df.groupby('is_suspeito'):
    nome = 'Suspeito' if label else 'Normal'
    cor = COLORS['suspeito'] if label else COLORS['normal']
    vals = grupo['qtd_destinos_alto_risco'].clip(upper=15)
    ax.hist(vals, bins=range(0, 17), alpha=0.6, label=nome, color=cor, density=True)
ax.set_title("Destinos de Alto Risco\n(GAFI/FATF)")
ax.set_xlabel("Quantidade")
ax.set_ylabel("Densidade")
ax.legend()

# 4.4 Saques após depósitos
ax = axes[1, 0]
for label, grupo in df.groupby('is_suspeito'):
    nome = 'Suspeito' if label else 'Normal'
    cor = COLORS['suspeito'] if label else COLORS['normal']
    vals = grupo['qtd_saque_apos_deposito'].clip(upper=15)
    ax.hist(vals, bins=range(0, 17), alpha=0.6, label=nome, color=cor, density=True)
ax.set_title("Saques Logo Após Depósitos")
ax.set_xlabel("Quantidade")
ax.set_ylabel("Densidade")
ax.legend()

# 4.5 % horário atípico
ax = axes[1, 1]
for label, grupo in df.groupby('is_suspeito'):
    nome = 'Suspeito' if label else 'Normal'
    cor = COLORS['suspeito'] if label else COLORS['normal']
    ax.hist(grupo['pct_horario_atipico'] * 100, bins=50, alpha=0.6, label=nome, color=cor, density=True)
ax.set_title("% Transações em Horário Atípico\n(22h - 6h)")
ax.set_xlabel("% horário atípico")
ax.set_ylabel("Densidade")
ax.legend()

# 4.6 % valores redondos
ax = axes[1, 2]
for label, grupo in df.groupby('is_suspeito'):
    nome = 'Suspeito' if label else 'Normal'
    cor = COLORS['suspeito'] if label else COLORS['normal']
    ax.hist(grupo['pct_valores_redondos'] * 100, bins=50, alpha=0.6, label=nome, color=cor, density=True)
ax.set_title("% Valores Redondos")
ax.set_xlabel("% valores redondos")
ax.set_ylabel("Densidade")
ax.legend()

plt.tight_layout()
plt.savefig(f"{output_dir}/03_indicadores_pld.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Gráfico salvo: 03_indicadores_pld.png")

# Insights PLD
print("\n🔍 INSIGHTS DE ALERTAS PLD:")
print(f"   • Structuring médio - Suspeitos: {df[df['is_suspeito']]['qtd_perto_limite_reporte'].mean():.1f} vs Normais: {df[~df['is_suspeito']]['qtd_perto_limite_reporte'].mean():.1f}")
print(f"   • Destinos alto risco - Suspeitos: {df[df['is_suspeito']]['qtd_destinos_alto_risco'].mean():.1f} vs Normais: {df[~df['is_suspeito']]['qtd_destinos_alto_risco'].mean():.1f}")
print(f"   • % horário atípico - Suspeitos: {df[df['is_suspeito']]['pct_horario_atipico'].mean()*100:.1f}% vs Normais: {df[~df['is_suspeito']]['pct_horario_atipico'].mean()*100:.1f}%")
print(f"   • Saque após depósito - Suspeitos: {df[df['is_suspeito']]['qtd_saque_apos_deposito'].mean():.1f} vs Normais: {df[~df['is_suspeito']]['qtd_saque_apos_deposito'].mean():.1f}")


# =============================================================================
# 5. ANÁLISE DE CORRELAÇÕES
# =============================================================================
print("\n" + "=" * 70)
print("5. ANÁLISE DE CORRELAÇÕES")
print("=" * 70)

# Selecionar variáveis numéricas relevantes
vars_numericas = [
    'idade_conta_meses', 'renda_declarada', 'qtd_contas_vinculadas',
    'alteracoes_cadastrais_6m', 'volume_total_6m', 'volume_medio_mensal',
    'coef_variacao_mensal', 'qtd_transacoes_6m', 'valor_medio_transacao',
    'pct_especie', 'qtd_perto_limite_reporte', 'qtd_transacoes_internacionais',
    'qtd_destinos_alto_risco', 'concentracao_top5_contrapartes',
    'pct_horario_atipico', 'razao_volume_renda', 'qtd_saque_apos_deposito',
    'pct_valores_redondos', 'is_suspeito'
]

df_corr = df[vars_numericas].copy()
df_corr['is_suspeito'] = df_corr['is_suspeito'].astype(int)

# 5.1 Heatmap de correlações
fig, ax = plt.subplots(figsize=(16, 14))
corr_matrix = df_corr.corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, vmin=-1, vmax=1, square=True, ax=ax,
            cbar_kws={'label': 'Correlação de Pearson'},
            annot_kws={'size': 8})
ax.set_title("Matriz de Correlações", fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{output_dir}/04_correlacoes_heatmap.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Gráfico salvo: 04_correlacoes_heatmap.png")

# 5.2 Correlação com o target
print("\n📊 Correlação com is_suspeito (ordenado por valor absoluto):")
corr_target = corr_matrix['is_suspeito'].drop('is_suspeito').abs().sort_values(ascending=False)
for var, val in corr_target.items():
    sinal = corr_matrix.loc[var, 'is_suspeito']
    barra = '█' * int(val * 40)
    print(f"   {var:<38s} | {'+'if sinal>0 else '-'}{val:.3f} | {barra}")

# 5.3 Top features: scatter plots com o target
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle("Top 6 Features vs Classe (Suspeito)", fontsize=16, fontweight='bold', y=1.02)

top_features = corr_target.head(6).index.tolist()
for ax, feat in zip(axes.flatten(), top_features):
    for label, grupo in df.groupby('is_suspeito'):
        nome = 'Suspeito' if label else 'Normal'
        cor = COLORS['suspeito'] if label else COLORS['normal']
        sample = grupo.sample(min(500, len(grupo)), random_state=42)
        ax.scatter(sample[feat], sample.index, alpha=0.3, s=10, color=cor, label=nome)
    ax.set_xlabel(feat)
    ax.set_title(f"{feat}\n(corr: {corr_matrix.loc[feat, 'is_suspeito']:.3f})")
    ax.legend(markerscale=3)

plt.tight_layout()
plt.savefig(f"{output_dir}/05_top_features_scatter.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Gráfico salvo: 05_top_features_scatter.png")


# =============================================================================
# 6. ANÁLISE DAS TRANSAÇÕES INDIVIDUAIS
# =============================================================================
print("\n" + "=" * 70)
print("6. ANÁLISE DAS TRANSAÇÕES INDIVIDUAIS")
print("=" * 70)

# Merge para ter o label de suspeito
df_txn = df_transacoes.merge(df[['cliente_id', 'is_suspeito']], on='cliente_id', how='left')

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("Análise de Transações Individuais", fontsize=16, fontweight='bold', y=1.02)

# 6.1 Distribuição de valores por tipo
ax = axes[0, 0]
df_txn_sample = df_txn.sample(50000, random_state=42)
for label in [False, True]:
    nome = 'Suspeito' if label else 'Normal'
    cor = COLORS['suspeito'] if label else COLORS['normal']
    dados = df_txn_sample[df_txn_sample['is_suspeito'] == label]['valor']
    ax.hist(np.log10(dados + 1), bins=60, alpha=0.5, label=nome, color=cor, density=True)
ax.set_title("Distribuição de Valores (log10)")
ax.set_xlabel("log10(Valor R$)")
ax.set_ylabel("Densidade")
ax.axvline(x=np.log10(50000), color='red', linestyle='--', alpha=0.7, label='Limite COAF (R$50k)')
ax.legend()

# 6.2 Tipo de transação por classe
ax = axes[0, 1]
tipo_counts = df_txn.groupby(['tipo_transacao', 'is_suspeito']).size().unstack(fill_value=0)
tipo_pct = tipo_counts.div(tipo_counts.sum(axis=0), axis=1) * 100
tipo_pct.columns = ['Normal', 'Suspeito']
tipo_pct.sort_values('Suspeito', ascending=True).plot(
    kind='barh', ax=ax, color=[COLORS['normal'], COLORS['suspeito']], edgecolor='white')
ax.set_title("Tipo de Transação por Classe")
ax.set_xlabel("% do total de transações")
ax.legend(title="Classe")

# 6.3 Distribuição por hora do dia
ax = axes[1, 0]
df_txn['hora_int'] = df_txn['hora'].str.split(':').str[0].astype(int)
for label in [False, True]:
    nome = 'Suspeito' if label else 'Normal'
    cor = COLORS['suspeito'] if label else COLORS['normal']
    dados = df_txn[df_txn['is_suspeito'] == label]['hora_int']
    ax.hist(dados, bins=24, range=(0, 24), alpha=0.5, label=nome, color=cor, density=True)
ax.set_title("Distribuição por Hora do Dia")
ax.set_xlabel("Hora")
ax.set_ylabel("Densidade")
ax.axvspan(22, 24, alpha=0.1, color='red', label='Horário atípico')
ax.axvspan(0, 6, alpha=0.1, color='red')
ax.legend()

# 6.4 Jurisdições internacionais (top 10)
ax = axes[1, 1]
txn_intl = df_txn[df_txn['is_internacional'] == True]
juris_susp = txn_intl[txn_intl['is_suspeito']]['jurisdicao_contraparte'].value_counts().head(10)
juris_norm = txn_intl[~txn_intl['is_suspeito']]['jurisdicao_contraparte'].value_counts().head(10)
juris_all = pd.DataFrame({'Suspeito': juris_susp, 'Normal': juris_norm}).fillna(0)
juris_all.sort_values('Suspeito', ascending=True).plot(
    kind='barh', ax=ax, color=[COLORS['suspeito'], COLORS['normal']], edgecolor='white')
ax.set_title("Top Jurisdições Internacionais")
ax.set_xlabel("Nº de transações")
ax.legend(title="Classe")

plt.tight_layout()
plt.savefig(f"{output_dir}/06_transacoes_individuais.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Gráfico salvo: 06_transacoes_individuais.png")

# Insight sobre structuring
limite = 50000
txn_perto_limite = df_txn[(df_txn['valor'] >= limite * 0.9) & (df_txn['valor'] < limite)]
pct_susp_structuring = txn_perto_limite['is_suspeito'].mean() * 100
print(f"\n🔍 STRUCTURING: {pct_susp_structuring:.1f}% das transações entre R$45k-R$50k são de clientes suspeitos")


# =============================================================================
# 7. ANÁLISE DE ALERTAS HISTÓRICOS
# =============================================================================
print("\n" + "=" * 70)
print("7. ANÁLISE DE ALERTAS HISTÓRICOS")
print("=" * 70)

df_alt = df_alertas.merge(df[['cliente_id', 'is_suspeito']], on='cliente_id', how='left')

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("Análise de Alertas Históricos PLD", fontsize=16, fontweight='bold', y=1.05)

# 7.1 Alertas por status
ax = axes[0]
status_counts = df_alt.groupby(['status', 'is_suspeito']).size().unstack(fill_value=0)
status_counts.columns = ['Normal', 'Suspeito']
status_counts.plot(kind='bar', ax=ax, color=[COLORS['normal'], COLORS['suspeito']], edgecolor='white')
ax.set_title("Alertas por Status")
ax.set_ylabel("Quantidade")
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')
ax.legend(title="Classe")

# 7.2 Tipo de alerta mais frequente (suspeitos)
ax = axes[1]
tipo_alerta_susp = df_alt[df_alt['is_suspeito']]['tipo_alerta'].value_counts()
tipo_alerta_susp.plot(kind='barh', ax=ax, color=COLORS['suspeito'], edgecolor='white')
ax.set_title("Tipos de Alerta (Suspeitos)")
ax.set_xlabel("Quantidade")

# 7.3 Score dos alertas
ax = axes[2]
for label in [False, True]:
    nome = 'Suspeito' if label else 'Normal'
    cor = COLORS['suspeito'] if label else COLORS['normal']
    dados = df_alt[df_alt['is_suspeito'] == label]['score_alerta']
    ax.hist(dados, bins=30, alpha=0.6, label=nome, color=cor, density=True)
ax.set_title("Score dos Alertas")
ax.set_xlabel("Score")
ax.set_ylabel("Densidade")
ax.legend()

plt.tight_layout()
plt.savefig(f"{output_dir}/07_alertas_historicos.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Gráfico salvo: 07_alertas_historicos.png")


# =============================================================================
# 8. RESUMO: PODER DISCRIMINATIVO DAS FEATURES
# =============================================================================
print("\n" + "=" * 70)
print("8. RESUMO — PODER DISCRIMINATIVO DAS FEATURES")
print("=" * 70)

# Calcular separação entre classes para cada feature
resultados = []
for col in vars_numericas[:-1]:  # exclui is_suspeito
    media_norm = df[~df['is_suspeito']][col].mean()
    media_susp = df[df['is_suspeito']][col].mean()
    std_norm = df[~df['is_suspeito']][col].std()
    std_susp = df[df['is_suspeito']][col].std()

    # Cohen's d (tamanho do efeito)
    pooled_std = np.sqrt((std_norm**2 + std_susp**2) / 2)
    cohens_d = abs(media_susp - media_norm) / pooled_std if pooled_std > 0 else 0

    # Correlação com target
    corr_val = abs(corr_matrix.loc[col, 'is_suspeito'])

    resultados.append({
        'feature': col,
        'media_normal': media_norm,
        'media_suspeito': media_susp,
        'razao': media_susp / media_norm if media_norm > 0 else np.inf,
        'cohens_d': cohens_d,
        'correlacao_abs': corr_val
    })

df_resumo = pd.DataFrame(resultados).sort_values('cohens_d', ascending=False)

print("\n📊 Features ordenadas por poder discriminativo (Cohen's d):\n")
print(f"   {'Feature':<38s} | {'Média Normal':>14s} | {'Média Susp.':>14s} | {'Razão':>7s} | {'Cohen d':>8s} | {'|Corr|':>7s}")
print("   " + "-" * 100)
for _, row in df_resumo.iterrows():
    emoji = "🔴" if row['cohens_d'] > 1.0 else ("🟡" if row['cohens_d'] > 0.5 else "⚪")
    print(f"   {emoji} {row['feature']:<36s} | {row['media_normal']:>14,.2f} | {row['media_suspeito']:>14,.2f} | {row['razao']:>6.1f}x | {row['cohens_d']:>8.3f} | {row['correlacao_abs']:>7.3f}")

# Gráfico final de ranking
fig, ax = plt.subplots(figsize=(12, 10))
colors = ['#F44336' if d > 1.0 else ('#FF9800' if d > 0.5 else '#607D8B')
          for d in df_resumo['cohens_d'].values]
bars = ax.barh(range(len(df_resumo)), df_resumo['cohens_d'].values, color=colors, edgecolor='white')
ax.set_yticks(range(len(df_resumo)))
ax.set_yticklabels(df_resumo['feature'].values)
ax.set_xlabel("Cohen's d (tamanho do efeito)")
ax.set_title("Poder Discriminativo das Features\n(🔴 Alto d>1.0  |  🟡 Médio d>0.5  |  ⚪ Baixo)", fontsize=14, fontweight='bold')
ax.axvline(x=0.5, color='orange', linestyle='--', alpha=0.5)
ax.axvline(x=1.0, color='red', linestyle='--', alpha=0.5)
ax.invert_yaxis()

for bar, val in zip(bars, df_resumo['cohens_d'].values):
    ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2,
            f'{val:.2f}', va='center', fontsize=9)

plt.tight_layout()
plt.savefig(f"{output_dir}/08_ranking_features.png", dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ Gráfico salvo: 08_ranking_features.png")


# =============================================================================
# CONCLUSÕES DA EDA
# =============================================================================
print("\n" + "=" * 70)
print("CONCLUSÕES DA EDA PARA MODELAGEM")
print("=" * 70)

top_5 = df_resumo.head(5)['feature'].tolist()
print(f"""
📌 TOP 5 FEATURES mais discriminativas:
   1. {top_5[0]}
   2. {top_5[1]}
   3. {top_5[2]}
   4. {top_5[3]}
   5. {top_5[4]}

📌 PADRÕES DE LAVAGEM IDENTIFICADOS:
   • Clientes suspeitos movimentam ~{df[df['is_suspeito']]['razao_volume_renda'].mean():.0f}x mais
     que sua renda declarada (vs ~{df[~df['is_suspeito']]['razao_volume_renda'].mean():.1f}x dos normais)
   • Alta concentração em espécie (~{df[df['is_suspeito']]['pct_especie'].mean()*100:.0f}%)
   • Padrão de structuring evidente (transações próximas a R$50k)
   • Operações frequentes com jurisdições GAFI de alto risco
   • Atividade em horários atípicos (22h-6h)

📌 RECOMENDAÇÕES PARA MODELAGEM:
   • O dataset é desbalanceado (1:{contagem[False]//contagem[True]}) — usar SMOTE ou class_weight
   • Variáveis com alta correlação entre si podem causar multicolinearidade
     (ex: volume_total e volume_medio) — considerar PCA ou seleção
   • Features de contagem (structuring, saques) podem se beneficiar de binning
   • Considerar interações: PEP × volume alto, conta nova × muitas transações

📁 Todos os gráficos salvos em: {output_dir}/
""")
