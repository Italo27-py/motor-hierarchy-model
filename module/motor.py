import numpy as np
from itertools import combinations

# Tabela de Índice Aleatório (RI) de Saaty para matrizes de ordem 1 a 15
RI_TABELA = {
    1: 0.00, 2: 0.00, 3: 0.58, 4: 0.90, 5: 1.12,
    6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49,
    11: 1.51, 12: 1.48, 13: 1.56, 14: 1.57, 15: 1.59,
}
#=================#

def construir_matriz(itens, julgamentos):
    n = len(itens) # Give the N size
    if n < 2:
        raise ValueError ("É necessário informar pelo menos 2 itens.")
    matriz = np.eye(n, dtype=float) # Creates as NxN matrix, with the main diagonal fill all of 1.0
    #using float because is important for values
    indices = {item:idx for idx,item in enumerate(itens)}
    if len(indices) != n:
        raise ValueError ("A lista de itens não pode conter nomes repetidos.")

    escala_saaty = {1,2,3,4,5,6,7,8,9}
    escala_completa = escala_saaty | {1 / v for v in escala_saaty}
    pares_vistos=set()

    for (item_a, item_b), valor in julgamentos.items():
        # 1. Both names must exist in `itens`;
        if item_a not in indices or item_b not in indices: # Search in O(1) "dictionary search"
            raise ValueError(f"Item inválido no julgamento: ({item_a}, {item_b})")

        # 2. Cannot compare an item with itself;
        if item_a == item_b:
            raise ValueError(f"Não é permitido comparar {item_a} consigo mesmo.")

        # 3. Value must belong to the Saaty scale.
        if not any(np.isclose(valor, s)for s in escala_completa):
            raise ValueError(f"Valor {valor} fora da escala de Saaty (1-9 ou reciprocos)")

        i = indices[item_a]
        j = indices[item_b]
        par = min(i,j), max(i,j)
        if par in pares_vistos:
            raise ValueError(f"Julgamento duplicado para o par: ({item_a}, {item_b})")
        pares_vistos.add(par)

        matriz[i, j] = valor
        matriz[j, i] = 1 / valor

    if np.any(matriz == 0):
        raise ValueError ("Todos os pares de itens devem ser julgados.")
    return matriz

#=================#

def calcular_prioridades(matriz): #Metodo do autovetor (saaty)
    matriz = np.asarray(matriz, dtype=float)
    if matriz.ndim != 2 or matriz.shape[0] != matriz.shape[1]:
        raise ValueError("A matriz deve ser quadrada.")
    if matriz.shape[0] < 2:
        raise ValueError("A matriz deve ter dimensão pelo menos 2x2.")
    if np.any(matriz <= 0):
        raise ValueError("Todos os elementos da matriz devem ser positivos.")

    # Calcular o autovetor principal
    autovalores, autovetores = np.linalg.eig(matriz)
    # autovalores é um vetor 1D com os n autovalores da matriz
    # autovetores é uma matriz 2D onde cada coluna é um autovetor correspondente ao autovalor na mesma posição do vetor autovalores
    
    # Encontrar o índice do maior autovalor
    indice_maior_autovalor = np.argmax(autovalores.real)
    lambda_max = float(autovalores[indice_maior_autovalor].real)
    
    # Extrair e normalizar o autovetor correspondente ao maior autovalor
    autovetor_principal = np.abs(autovetores[:, indice_maior_autovalor].real)
    pesos = autovetor_principal / np.sum(autovetor_principal)

    # Retornar os pesos normalizados e o maior autovalor

    return pesos, lambda_max
    
def calcular_consistencia(matriz, lambda_max):
    matriz = np.asarray(matriz, dtype=float)
    if matriz.ndim != 2 or matriz.shape[0] != matriz.shape[1]:
        raise ValueError("A matriz deve ser quadrada.")
    n = matriz.shape[0]
    if n < 2:
        raise ValueError("A matriz deve ter dimensão pelo menos 2x2.")
    if lambda_max <= 0:
        raise ValueError("O maior autovalor deve ser positivo.")

    # Índice de Consistência (CI)
    CI = max(0.0, (lambda_max - n) / (n - 1))

    RI = RI_TABELA.get(n, None)
    if RI is None:
        raise ValueError(f"Índice Aleatório não definido para matrizes de ordem {n}.")

    # Razão de Consistência (CR)
    CR = 0.0 if RI == 0 else CI / RI

    return CI, CR


def agregar_hierarquia(criterios, pesos_criterios, alternativas, pesos_alternativas):
    pesos_criterios = np.asarray(pesos_criterios, dtype=float)

    if len(criterios) < 2:
        raise ValueError("É necessário informar pelo menos 2 critérios.")
    if len(set(criterios)) != len(criterios):
        raise ValueError("A lista de critérios não pode conter nomes repetidos.")
    if len(alternativas) < 2:
        raise ValueError("É necessário informar pelo menos 2 alternativas.")
    if len(set(alternativas)) != len(alternativas):
        raise ValueError("A lista de alternativas não pode conter nomes repetidos.")
    if pesos_criterios.ndim != 1 or pesos_criterios.shape[0] != len(criterios):
        raise ValueError("O número de pesos de critérios não corresponde ao número de critérios.")
    if np.any(pesos_criterios < 0):
        raise ValueError("Os pesos dos critérios não podem ser negativos.")
    if not np.isclose(np.sum(pesos_criterios), 1.0):
        raise ValueError("Os pesos dos critérios devem somar 1.")

    if set(pesos_alternativas.keys()) != set(criterios):
        raise ValueError("As chaves do dicionário de pesos de alternativas devem corresponder aos critérios.")

    colunas = []
    for criterio in criterios:
        pesos_locais = np.asarray(pesos_alternativas[criterio], dtype=float)
        if pesos_locais.ndim != 1 or len(pesos_locais) != len(alternativas):
            raise ValueError(f"O número de pesos de alternativas para o critério '{criterio}' não corresponde ao número de alternativas.")
        if np.any(pesos_locais < 0):
            raise ValueError(f"Os pesos das alternativas para o critério '{criterio}' não podem ser negativos.")
        if not np.isclose(np.sum(pesos_locais), 1.0):
            raise ValueError(f"Os pesos das alternativas para o critério '{criterio}' devem somar 1.")
        colunas.append(pesos_locais)

    matriz_desempenho = np.column_stack(colunas)
    pontuacoes_finais = matriz_desempenho @ pesos_criterios

    ranking = sorted(
        [(alt, float(score)) for alt, score in zip(alternativas, pontuacoes_finais)],
        key=lambda x: x[1],
        reverse=True,
    )

    return ranking


if __name__ == "__main__":
    itens = ["custo", "qualidade", "prazo"]
    pares = list(combinations(itens, 2))
    valores = [3, 5, 2]

    julgamentos = dict(zip(pares, valores))
    matriz = construir_matriz(itens, julgamentos)
    pesos, lambda_max = calcular_prioridades(matriz)
    CI, CR = calcular_consistencia(matriz, lambda_max)

    print("Dicionário gerado:", julgamentos)
    print("\nMatriz AHP:\n", matriz)
    print("\nPrioridades dos critérios:")
    for item, peso in zip(itens, pesos):
        print(f"  {item}: {peso:.4f} ({peso * 100:.2f}%)")
    print(f"\nLambda máx: {lambda_max:.4f}")
    print(f"Índice de Consistência: {CI:.4f}")
    print(f"Razão de Consistência: {CR:.4f}")

    # Exemplo rápido da agregação hierárquica
    alternativas = ["Fornecedor A", "Fornecedor B", "Fornecedor C"]
    pesos_alternativas = {
        "custo": [0.60, 0.30, 0.10],
        "qualidade": [0.20, 0.50, 0.30],
        "prazo": [0.25, 0.25, 0.50],
    }
    ranking = agregar_hierarquia(itens, pesos, alternativas, pesos_alternativas)
    print("\nRanking final das alternativas:")
    for pos, (alt, score) in enumerate(ranking, start=1):
        print(f"  {pos}º {alt}: {score:.4f} ({score * 100:.2f}%)")
    