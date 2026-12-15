import numpy as np
from itertools import combinations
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
            raise ValueError
        pares_vistos.add(par)

        matriz[i, j] = valor
        matriz[j, i] = 1 / valor

    if np.any(matriz == 0):
        raise ValueError
    return matriz

itens = ["custo", "qualidade", "prazo"]

# O Python gera automaticamente: [('custo', 'qualidade'), ('custo', 'prazo'), ('qualidade', 'prazo')]
pares = list(combinations(itens, 2))
valores = [3, 5, 2]  # notas na mesma ordem dos pares

julgamentos = dict(zip(pares, valores))
matriz = construir_matriz(itens, julgamentos)

print("Dicionário gerado:", julgamentos)
print("\nMatriz AHP:\n", matriz)


#=================#
def calcular_prioridades(matriz):