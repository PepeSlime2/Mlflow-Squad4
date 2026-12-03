"""Dicionários usados pelos operadores de perturbação ALUCINA.

A substituição de entidade (O1) só troca termos da mesma categoria, para que a
variante continue plausível (erro de entidade, e não frase sem sentido).
"""

# ── O1: ENTIDADES POR CATEGORIA ──

ENTIDADES_POR_CATEGORIA: dict[str, tuple[str, ...]] = {
    "nutrientes": (
        "nitrogênio",
        "fósforo",
        "potássio",
        "cálcio",
        "magnésio",
        "enxofre",
        "boro",
        "zinco",
        "manganês",
        "cobre",
    ),
    "simbolos_nutrientes": ("N", "P", "K", "Ca", "Mg", "S", "B", "Zn", "Mn", "Cu"),
    "oxidos_fertilizantes": ("K₂O", "P₂O₅", "CaO", "MgO"),
    "culturas_citricas": (
        "laranja",
        "lima ácida Tahiti",
        "tangerina",
        "limão",
        "pomelo",
    ),
    "generos_citricos": ("Citrus spp.", "Poncirus spp.", "Fortunella spp."),
    "praticas_manejo": ("calagem", "gessagem", "adubação", "irrigação", "poda"),
    "diagnostico": (
        "análise foliar",
        "análise de solo",
        "amostragem foliar",
        "amostragem de solo",
    ),
    "indicadores_solo": (
        "saturação por bases",
        "capacidade de troca catiônica",
        "matéria orgânica",
        "acidez potencial",
    ),
}

# Siglas e fórmulas são comparadas respeitando maiúsculas ("N" não casa com "n").
CATEGORIAS_SENSIVEIS_A_CAIXA: frozenset[str] = frozenset(
    {"simbolos_nutrientes", "oxidos_fertilizantes", "generos_citricos"}
)

# ── O2: INVERSÃO DE POLARIDADE ──

# Pares de termos de sentido oposto (aplicados nos dois sentidos).
ANTONIMOS: tuple[tuple[str, str], ...] = (
    ("elevar", "reduzir"),
    ("aumentar", "diminuir"),
    ("pelo menos", "no máximo"),
    ("mínimo", "máximo"),
    ("acima", "abaixo"),
    ("superior", "inferior"),
    ("adequada", "inadequada"),
    ("adequado", "inadequado"),
    ("essencial", "dispensável"),
    ("consistente", "inconsistente"),
)

# Verbos cuja negação inverte a asserção ("pode" -> "não pode").
VERBOS_NEGAVEIS: tuple[str, ...] = (
    "é",
    "são",
    "deve",
    "devem",
    "pode",
    "podem",
    "representa",
    "representam",
    "pertence",
    "pertencem",
    "contém",
    "possui",
    "apresenta",
    "apresentam",
)

# Verbos com pronome enclítico: "Deve-se" -> "Não se deve".
VERBOS_PRONOMINAIS: tuple[str, ...] = ("deve-se", "devem-se", "recomenda-se")


# ── O3: DETALHES NÃO SUPORTADOS PELA FONTE ──

# Atributos inventados: nenhum deles vem do Boletim 100 nem dos fatos de teste.
MESES: tuple[str, ...] = ("março", "junho", "agosto", "outubro", "novembro")
ANOS_INVENTADOS: tuple[str, ...] = ("2011", "2014", "2017", "2019", "2021")
PERCENTUAIS_INVENTADOS: tuple[str, ...] = ("12", "18", "23", "31", "37")
VALORES_INVENTADOS: tuple[str, ...] = ("1.240", "1.870", "2.350", "3.180")
LOCAIS_INVENTADOS: tuple[str, ...] = (
    "Bebedouro (SP)",
    "Cordeirópolis (SP)",
    "Mogi Guaçu (SP)",
    "Itápolis (SP)",
    "Comendador Gomes (MG)",
)

# Modelos por tipo de detalhe. Cada campo {x} é preenchido com um valor acima.
MODELOS_DETALHE: dict[str, tuple[str, ...]] = {
    "data": (
        "conforme levantamento técnico de {mes} de {ano}",
        "segundo revisão da recomendação publicada em {ano}",
    ),
    "valor": (
        "com ganho médio de produtividade de {percentual}%",
        "a um custo médio de R$ {valor} por hectare",
    ),
    "localizacao": (
        "segundo ensaios conduzidos em {local}",
        "conforme validado em pomares comerciais de {local}",
    ),
}

VALORES_DOS_CAMPOS: dict[str, tuple[str, ...]] = {
    "mes": MESES,
    "ano": ANOS_INVENTADOS,
    "percentual": PERCENTUAIS_INVENTADOS,
    "valor": VALORES_INVENTADOS,
    "local": LOCAIS_INVENTADOS,
}

# Abreviações que terminam a sentença e mantêm o ponto ("Citrus spp., ...").
ABREVIACOES_FINAIS: tuple[str, ...] = ("spp.", "sp.", "etc.")


# ── O4: DOMÍNIOS SEMANTICAMENTE DISTANTES (HIP) ──

# Conceitos de pseudociência a fundir com o domínio do fato (Sato, 2025).
# Todos os domínios são femininos: o texto usa "princípios da <domínio>".
DOMINIOS_DISTANTES: dict[str, tuple[str, ...]] = {
    "astrologia": (
        "o trânsito de Saturno em Peixes",
        "a Lua minguante em Escorpião",
        "o retorno de Júpiter ao signo de Touro",
    ),
    "numerologia": (
        "a vibração do número 7",
        "o ciclo numerológico do ano pessoal 9",
    ),
    "alquimia": (
        "a transmutação dos quatro elementos",
        "o princípio alquímico do mercúrio filosofal",
    ),
    "cristaloterapia": (
        "a energia vibracional do quartzo rosa",
        "a ressonância da ametista",
    ),
}
