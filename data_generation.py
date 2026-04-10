"""
Geração de Base de Dados Sintética para Score de Risco PLD
===========================================================
Gera ~10.000 clientes com dados cadastrais, transacionais e comportamentais.
Aproximadamente 8% dos clientes possuem padrões genuinamente suspeitos.

Autor: [Seu Nome]
Projeto: Customer Risk Scoring para PLD
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import os

# Reprodutibilidade
np.random.seed(42)
random.seed(42)

# ==============================================================
# CONFIGURAÇÕES GERAIS
# ==============================================================
N_CLIENTES = 10_000
PCT_SUSPEITOS = 0.08  # 8% da base
DATA_REF = datetime(2025, 3, 31)  # Data de referência
LIMITE_REPORTE_BACEN = 50_000  # R$ 50.000 (limite para comunicação ao COAF)

# Jurisdições de alto risco (baseado em listas GAFI/FATF)
JURISDICOES_ALTO_RISCO = [
    "Panamá", "Ilhas Cayman", "Ilhas Virgens Britânicas",
    "Suíça", "Emirados Árabes", "Bahamas", "Liechtenstein"
]

JURISDICOES_NORMAIS = [
    "Brasil", "Estados Unidos", "Portugal", "Alemanha",
    "Argentina", "Chile", "Japão", "Canadá", "França", "Espanha"
]

SETORES_ALTO_RISCO = [
    "Comércio de Joias", "Casa de Câmbio", "Comércio de Veículos",
    "Imobiliário", "Jogos e Apostas", "Comércio de Arte"
]

SETORES_NORMAIS = [
    "Tecnologia", "Saúde", "Educação", "Varejo", "Alimentação",
    "Serviços Financeiros", "Consultoria", "Indústria", "Agronegócio",
    "Transporte", "Construção Civil", "Telecomunicações"
]

ESTADOS_BR = [
    "SP", "RJ", "MG", "BA", "PR", "RS", "PE", "CE",
    "PA", "MA", "SC", "GO", "AM", "ES", "PB", "RN",
    "MT", "AL", "PI", "DF", "MS", "SE", "RO", "TO", "AC", "AP", "RR"
]

# Pesos para estados (SP e RJ com mais clientes)
PESOS_ESTADOS = [0.25, 0.15, 0.10, 0.06, 0.06, 0.06, 0.04, 0.04,
                 0.03, 0.02, 0.03, 0.02, 0.02, 0.02, 0.01, 0.01,
                 0.01, 0.01, 0.01, 0.018, 0.01, 0.005, 0.005, 0.005,
                 0.003, 0.002, 0.002]


# ==============================================================
# FUNÇÕES AUXILIARES
# ==============================================================

def gerar_cpf_cnpj(tipo_pessoa):
    """Gera CPF ou CNPJ fictício (formato válido, dados fictícios)."""
    if tipo_pessoa == "PF":
        nums = [random.randint(0, 9) for _ in range(9)]
        # Dígitos verificadores simplificados (fictícios)
        nums.append(random.randint(0, 9))
        nums.append(random.randint(0, 9))
        return f"{''.join(map(str, nums[:3]))}.{''.join(map(str, nums[3:6]))}.{''.join(map(str, nums[6:9]))}-{''.join(map(str, nums[9:]))}"
    else:
        nums = [random.randint(0, 9) for _ in range(12)]
        nums.append(random.randint(0, 9))
        nums.append(random.randint(0, 9))
        return f"{''.join(map(str, nums[:2]))}.{''.join(map(str, nums[2:5]))}.{''.join(map(str, nums[5:8]))}/{''.join(map(str, nums[8:12]))}-{''.join(map(str, nums[12:]))}"


def gerar_dados_cadastrais(n, suspeitos_idx):
    """Gera dados cadastrais para n clientes."""
    dados = []

    for i in range(n):
        is_suspeito = i in suspeitos_idx

        # Tipo de pessoa: PJ mais comum entre suspeitos
        if is_suspeito:
            tipo_pessoa = np.random.choice(["PF", "PJ"], p=[0.4, 0.6])
        else:
            tipo_pessoa = np.random.choice(["PF", "PJ"], p=[0.75, 0.25])

        # Documento
        documento = gerar_cpf_cnpj(tipo_pessoa)

        # Idade da conta (em meses)
        if is_suspeito:
            # Suspeitos tendem a ter contas mais novas
            idade_conta = max(1, int(np.random.exponential(12)))
        else:
            idade_conta = max(1, int(np.random.exponential(36)))

        data_abertura = DATA_REF - timedelta(days=idade_conta * 30)

        # Estado
        estado = np.random.choice(ESTADOS_BR, p=PESOS_ESTADOS)

        # PEP (Pessoa Exposta Politicamente)
        if is_suspeito:
            is_pep = np.random.choice([True, False], p=[0.15, 0.85])
        else:
            is_pep = np.random.choice([True, False], p=[0.02, 0.98])

        # Setor de atuação
        if is_suspeito:
            if np.random.random() < 0.4:
                setor = np.random.choice(SETORES_ALTO_RISCO)
            else:
                setor = np.random.choice(SETORES_NORMAIS)
        else:
            if np.random.random() < 0.05:
                setor = np.random.choice(SETORES_ALTO_RISCO)
            else:
                setor = np.random.choice(SETORES_NORMAIS)

        # Renda/Faturamento declarado
        if tipo_pessoa == "PF":
            renda = max(1_000, np.random.lognormal(mean=8.5, sigma=0.8))
        else:
            renda = max(5_000, np.random.lognormal(mean=10.5, sigma=1.2))

        # Quantidade de contas vinculadas
        if is_suspeito:
            qtd_contas = np.random.choice([1, 2, 3, 4, 5], p=[0.2, 0.25, 0.25, 0.2, 0.1])
        else:
            qtd_contas = np.random.choice([1, 2, 3, 4, 5], p=[0.6, 0.25, 0.1, 0.04, 0.01])

        # Alterações cadastrais nos últimos 6 meses
        if is_suspeito:
            alteracoes_cadastrais = np.random.poisson(4)
        else:
            alteracoes_cadastrais = np.random.poisson(0.5)

        dados.append({
            "cliente_id": f"CLI_{i+1:06d}",
            "documento": documento,
            "tipo_pessoa": tipo_pessoa,
            "data_abertura": data_abertura.strftime("%Y-%m-%d"),
            "idade_conta_meses": idade_conta,
            "estado": estado,
            "is_pep": is_pep,
            "setor_atuacao": setor,
            "renda_declarada": round(renda, 2),
            "qtd_contas_vinculadas": qtd_contas,
            "alteracoes_cadastrais_6m": alteracoes_cadastrais,
            "is_suspeito": is_suspeito
        })

    return pd.DataFrame(dados)


def gerar_dados_transacionais(df_cadastro, suspeitos_idx):
    """Gera dados transacionais agregados (últimos 6 meses) para cada cliente."""
    dados = []

    for _, row in df_cadastro.iterrows():
        i = int(row["cliente_id"].split("_")[1]) - 1
        is_suspeito = i in suspeitos_idx
        renda = row["renda_declarada"]
        tipo = row["tipo_pessoa"]

        # ---- Volume mensal (6 meses) ----
        volumes_mensais = []
        for mes in range(6):
            if is_suspeito:
                # Suspeitos: volume incompatível com renda e/ou picos
                if np.random.random() < 0.3:
                    # Mês com pico suspeito
                    vol = renda * np.random.uniform(5, 20)
                else:
                    vol = renda * np.random.uniform(1.5, 5)
            else:
                # Normais: volume compatível com renda
                vol = renda * np.random.uniform(0.3, 1.5)
            volumes_mensais.append(max(0, vol))

        volume_total_6m = sum(volumes_mensais)
        volume_medio_mensal = np.mean(volumes_mensais)
        volume_desvio_mensal = np.std(volumes_mensais)
        coef_variacao_mensal = volume_desvio_mensal / volume_medio_mensal if volume_medio_mensal > 0 else 0

        # Tendência (regressão linear simples nos volumes)
        x = np.arange(6)
        if np.std(x) > 0 and np.std(volumes_mensais) > 0:
            tendencia_volume = np.corrcoef(x, volumes_mensais)[0, 1]
        else:
            tendencia_volume = 0

        # ---- Quantidade de transações ----
        if is_suspeito:
            qtd_transacoes_6m = int(np.random.uniform(80, 500))
        else:
            qtd_transacoes_6m = int(np.random.uniform(5, 150))

        valor_medio_transacao = volume_total_6m / qtd_transacoes_6m if qtd_transacoes_6m > 0 else 0

        # ---- Transações em espécie ----
        if is_suspeito:
            pct_especie = np.random.beta(5, 3)  # Média ~62%
        else:
            pct_especie = np.random.beta(1.5, 8)  # Média ~16%

        volume_especie = volume_total_6m * pct_especie

        # ---- Transações próximas ao limite de reporte (structuring) ----
        if is_suspeito:
            # Simula "structuring": transações entre 90-100% do limite
            qtd_perto_limite = np.random.poisson(8)
        else:
            qtd_perto_limite = np.random.poisson(0.3)

        # ---- Transações internacionais ----
        if is_suspeito:
            qtd_internacionais = np.random.poisson(12)
            # Jurisdições de destino
            qtd_alto_risco = int(qtd_internacionais * np.random.uniform(0.3, 0.8))
        else:
            qtd_internacionais = np.random.poisson(2)
            qtd_alto_risco = int(qtd_internacionais * np.random.uniform(0, 0.1))

        pct_internacionais = qtd_internacionais / qtd_transacoes_6m if qtd_transacoes_6m > 0 else 0

        # ---- Contrapartes ----
        if is_suspeito:
            qtd_contrapartes = np.random.poisson(25)
            # Concentração alta em poucas contrapartes
            concentracao_top5 = np.random.uniform(0.6, 0.95)
        else:
            qtd_contrapartes = np.random.poisson(10)
            concentracao_top5 = np.random.uniform(0.2, 0.7)

        # ---- Horários atípicos (entre 22h e 6h) ----
        if is_suspeito:
            pct_horario_atipico = np.random.beta(3, 5)  # Média ~37%
        else:
            pct_horario_atipico = np.random.beta(1, 15)  # Média ~6%

        # ---- Transações nos fins de semana ----
        if is_suspeito:
            pct_fim_semana = np.random.beta(3, 5)
        else:
            pct_fim_semana = np.random.beta(1.5, 8)

        # ---- Razão volume/renda (indicador de incompatibilidade) ----
        razao_volume_renda = volume_total_6m / (renda * 6) if renda > 0 else 0

        # ---- Saques em espécie logo após depósitos ----
        if is_suspeito:
            qtd_saque_apos_deposito = np.random.poisson(6)
        else:
            qtd_saque_apos_deposito = np.random.poisson(0.5)

        # ---- Transações redondas (valores exatos como 10000, 5000) ----
        if is_suspeito:
            pct_valores_redondos = np.random.beta(4, 4)  # Média ~50%
        else:
            pct_valores_redondos = np.random.beta(1.5, 8)  # Média ~16%

        dados.append({
            "cliente_id": row["cliente_id"],
            "volume_total_6m": round(volume_total_6m, 2),
            "volume_medio_mensal": round(volume_medio_mensal, 2),
            "volume_desvio_mensal": round(volume_desvio_mensal, 2),
            "coef_variacao_mensal": round(coef_variacao_mensal, 4),
            "tendencia_volume": round(tendencia_volume, 4),
            "qtd_transacoes_6m": qtd_transacoes_6m,
            "valor_medio_transacao": round(valor_medio_transacao, 2),
            "pct_especie": round(pct_especie, 4),
            "volume_especie": round(volume_especie, 2),
            "qtd_perto_limite_reporte": qtd_perto_limite,
            "qtd_transacoes_internacionais": qtd_internacionais,
            "qtd_destinos_alto_risco": qtd_alto_risco,
            "pct_internacionais": round(pct_internacionais, 4),
            "qtd_contrapartes_unicas": max(1, qtd_contrapartes),
            "concentracao_top5_contrapartes": round(concentracao_top5, 4),
            "pct_horario_atipico": round(pct_horario_atipico, 4),
            "pct_fim_semana": round(pct_fim_semana, 4),
            "razao_volume_renda": round(razao_volume_renda, 4),
            "qtd_saque_apos_deposito": qtd_saque_apos_deposito,
            "pct_valores_redondos": round(pct_valores_redondos, 4),
            "volumes_mensais": volumes_mensais  # Para análise temporal
        })

    return pd.DataFrame(dados)


def gerar_historico_transacoes(df_cadastro, suspeitos_idx, n_transacoes_total=200_000):
    """
    Gera tabela granular de transações individuais.
    Útil para análises em SQL e construção de features adicionais.
    """
    transacoes = []
    tipos_transacao = ["PIX", "TED", "DOC", "Depósito Espécie",
                       "Saque Espécie", "Boleto", "Cartão", "Câmbio"]

    clientes_ids = df_cadastro["cliente_id"].tolist()

    for _ in range(n_transacoes_total):
        # Seleciona cliente (suspeitos geram mais transações)
        if np.random.random() < 0.25:
            # 25% das transações vêm dos 8% suspeitos
            idx = np.random.choice(list(suspeitos_idx))
        else:
            idx = np.random.randint(0, len(clientes_ids))

        cliente_id = clientes_ids[min(idx, len(clientes_ids) - 1)]
        i = int(cliente_id.split("_")[1]) - 1
        is_suspeito = i in suspeitos_idx
        renda = df_cadastro.iloc[i]["renda_declarada"]

        # Data da transação (últimos 6 meses)
        dias_atras = np.random.randint(0, 180)
        data_transacao = DATA_REF - timedelta(days=dias_atras)

        # Hora
        if is_suspeito and np.random.random() < 0.35:
            hora = np.random.choice(list(range(22, 24)) + list(range(0, 6)))
        else:
            hora = np.random.choice(range(7, 22))
        minuto = np.random.randint(0, 60)

        # Tipo
        if is_suspeito:
            tipo = np.random.choice(
                tipos_transacao,
                p=[0.15, 0.10, 0.05, 0.25, 0.20, 0.05, 0.05, 0.15]
            )
        else:
            tipo = np.random.choice(
                tipos_transacao,
                p=[0.30, 0.15, 0.10, 0.08, 0.07, 0.15, 0.13, 0.02]
            )

        # Valor
        if is_suspeito:
            if np.random.random() < 0.2:
                # Structuring: valor próximo ao limite
                valor = LIMITE_REPORTE_BACEN * np.random.uniform(0.90, 0.99)
            elif np.random.random() < 0.3:
                # Valor redondo suspeito
                valor = np.random.choice([5000, 10000, 15000, 20000, 25000, 30000, 40000, 49000])
            else:
                valor = np.random.lognormal(mean=9, sigma=1.5)
        else:
            valor = np.random.lognormal(mean=7, sigma=1.2)

        valor = round(max(10, valor), 2)

        # Contraparte (jurisdição)
        if tipo == "Câmbio" or (is_suspeito and np.random.random() < 0.3):
            if is_suspeito and np.random.random() < 0.5:
                jurisdicao = np.random.choice(JURISDICOES_ALTO_RISCO)
            else:
                jurisdicao = np.random.choice(JURISDICOES_NORMAIS)
            is_internacional = True
        else:
            jurisdicao = "Brasil"
            is_internacional = False

        transacoes.append({
            "transacao_id": f"TXN_{len(transacoes)+1:08d}",
            "cliente_id": cliente_id,
            "data_transacao": data_transacao.strftime("%Y-%m-%d"),
            "hora": f"{hora:02d}:{minuto:02d}",
            "tipo_transacao": tipo,
            "valor": valor,
            "jurisdicao_contraparte": jurisdicao,
            "is_internacional": is_internacional,
            "is_especie": tipo in ["Depósito Espécie", "Saque Espécie"]
        })

    return pd.DataFrame(transacoes)


def gerar_alertas_historicos(df_cadastro, suspeitos_idx):
    """
    Gera histórico de alertas PLD anteriores.
    Clientes suspeitos têm mais alertas no histórico.
    """
    alertas = []
    tipos_alerta = [
        "Movimentação incompatível com perfil",
        "Transações próximas ao limite de reporte",
        "Operações em jurisdições de alto risco",
        "Movimentação atípica em espécie",
        "Variação brusca de padrão transacional",
        "Múltiplas transferências para mesma contraparte",
        "Operações em horários atípicos",
        "Cliente PEP com movimentação elevada"
    ]

    status_alerta = ["Encerrado - Sem Indício", "Encerrado - Com Indício",
                     "Comunicado ao COAF", "Em Análise"]

    for _, row in df_cadastro.iterrows():
        i = int(row["cliente_id"].split("_")[1]) - 1
        is_suspeito = i in suspeitos_idx

        if is_suspeito:
            n_alertas = np.random.poisson(3)
        else:
            n_alertas = np.random.poisson(0.2)

        for _ in range(n_alertas):
            dias_atras = np.random.randint(0, 365)
            data_alerta = DATA_REF - timedelta(days=dias_atras)

            if is_suspeito:
                status = np.random.choice(
                    status_alerta,
                    p=[0.3, 0.3, 0.2, 0.2]
                )
            else:
                status = np.random.choice(
                    status_alerta,
                    p=[0.7, 0.15, 0.05, 0.1]
                )

            alertas.append({
                "alerta_id": f"ALT_{len(alertas)+1:06d}",
                "cliente_id": row["cliente_id"],
                "data_alerta": data_alerta.strftime("%Y-%m-%d"),
                "tipo_alerta": np.random.choice(tipos_alerta),
                "status": status,
                "score_alerta": round(np.random.uniform(0.3, 1.0) if is_suspeito
                                      else np.random.uniform(0.05, 0.5), 4)
            })

    return pd.DataFrame(alertas)


def gerar_resumo_base(df_cadastro, df_transacional, df_transacoes, df_alertas):
    """Imprime resumo estatístico da base gerada."""
    print("=" * 60)
    print("RESUMO DA BASE DE DADOS GERADA")
    print("=" * 60)

    n_total = len(df_cadastro)
    n_susp = df_cadastro["is_suspeito"].sum()

    print(f"\n📊 CLIENTES")
    print(f"   Total: {n_total:,}")
    print(f"   Suspeitos: {n_susp:,} ({n_susp/n_total*100:.1f}%)")
    print(f"   PF: {(df_cadastro['tipo_pessoa']=='PF').sum():,}")
    print(f"   PJ: {(df_cadastro['tipo_pessoa']=='PJ').sum():,}")
    print(f"   PEP: {df_cadastro['is_pep'].sum():,}")

    print(f"\n💰 TRANSAÇÕES AGREGADAS")
    print(f"   Volume médio mensal (normais): R$ {df_transacional[~df_cadastro['is_suspeito']]['volume_medio_mensal'].mean():,.2f}")
    print(f"   Volume médio mensal (suspeitos): R$ {df_transacional[df_cadastro['is_suspeito']]['volume_medio_mensal'].mean():,.2f}")
    print(f"   % espécie médio (normais): {df_transacional[~df_cadastro['is_suspeito']]['pct_especie'].mean()*100:.1f}%")
    print(f"   % espécie médio (suspeitos): {df_transacional[df_cadastro['is_suspeito']]['pct_especie'].mean()*100:.1f}%")

    print(f"\n📝 TRANSAÇÕES INDIVIDUAIS")
    print(f"   Total: {len(df_transacoes):,}")
    print(f"   Valor médio: R$ {df_transacoes['valor'].mean():,.2f}")
    print(f"   Valor mediano: R$ {df_transacoes['valor'].median():,.2f}")

    print(f"\n🚨 ALERTAS")
    print(f"   Total: {len(df_alertas):,}")
    print(f"   Comunicados ao COAF: {(df_alertas['status']=='Comunicado ao COAF').sum():,}")

    print(f"\n📁 ARQUIVOS GERADOS")
    print(f"   clientes_cadastro.csv")
    print(f"   clientes_transacional.csv")
    print(f"   transacoes_individuais.csv")
    print(f"   alertas_historicos.csv")
    print(f"   base_completa.csv (cadastro + transacional merged)")
    print("=" * 60)


# ==============================================================
# EXECUÇÃO PRINCIPAL
# ==============================================================

def main():
    print("🔄 Iniciando geração da base de dados sintética para PLD...\n")

    # Define quais clientes serão suspeitos
    n_suspeitos = int(N_CLIENTES * PCT_SUSPEITOS)
    suspeitos_idx = set(np.random.choice(N_CLIENTES, size=n_suspeitos, replace=False))

    # 1. Dados cadastrais
    print("📋 Gerando dados cadastrais...")
    df_cadastro = gerar_dados_cadastrais(N_CLIENTES, suspeitos_idx)

    # 2. Dados transacionais agregados
    print("💳 Gerando dados transacionais agregados...")
    df_transacional = gerar_dados_transacionais(df_cadastro, suspeitos_idx)
    # Remove coluna auxiliar de volumes mensais para o CSV
    df_transacional_export = df_transacional.drop(columns=["volumes_mensais"])

    # 3. Transações individuais
    print("📊 Gerando transações individuais (200k registros)...")
    df_transacoes = gerar_historico_transacoes(df_cadastro, suspeitos_idx)

    # 4. Alertas históricos
    print("🚨 Gerando histórico de alertas...")
    df_alertas = gerar_alertas_historicos(df_cadastro, suspeitos_idx)

    # 5. Base completa (merge cadastro + transacional)
    df_completa = df_cadastro.merge(df_transacional_export, on="cliente_id", how="left")

    # Criar diretório de saída
    output_dir = "data/raw"
    os.makedirs(output_dir, exist_ok=True)

    # Salvar CSVs
    df_cadastro.to_csv(f"{output_dir}/clientes_cadastro.csv", index=False)
    df_transacional_export.to_csv(f"{output_dir}/clientes_transacional.csv", index=False)
    df_transacoes.to_csv(f"{output_dir}/transacoes_individuais.csv", index=False)
    df_alertas.to_csv(f"{output_dir}/alertas_historicos.csv", index=False)
    df_completa.to_csv(f"{output_dir}/base_completa.csv", index=False)

    # Resumo
    gerar_resumo_base(df_cadastro, df_transacional, df_transacoes, df_alertas)

    print("\n✅ Base gerada com sucesso!")


if __name__ == "__main__":
    main()
