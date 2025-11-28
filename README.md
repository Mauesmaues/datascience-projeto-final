
# Detecção de Recorrência de Câncer de Mama com Árvore de Decisão

Este repositório apresenta um estudo de classificação para identificar recorrência de câncer de mama, utilizando o algoritmo de Árvore de Decisão sobre o conjunto de dados `breast-cancer.csv`. O objetivo é prever a recorrência da doença a partir de variáveis clínicas, tanto categóricas quanto numéricas.

## Estrutura dos Arquivos

- `classificador.py`: script principal do projeto
- `breast-cancer.csv`: base de dados utilizada

## Informações do Dataset

O arquivo `breast-cancer.csv` possui 286 exemplos de pacientes com diagnóstico de câncer de mama. As colunas disponíveis são:

- idade
- estado menopausal
- tamanho do tumor
- número de linfonodos
- presença de cápsula nos linfonodos
- grau de malignidade
- lado do seio afetado
- quadrante da mama
- exposição à radiação
- classe (target)

A variável alvo é chamada de `Class`, podendo assumir os valores:

- `no-recurrence-events`
- `recurrence-events`

## Etapas de Pré-processamento

O tratamento dos dados envolveu:

1. Exclusão de linhas com valores faltantes ("?")
2. Transformação de variáveis categóricas em numéricas via One-Hot Encoding
3. Separação entre atributos (X) e variável alvo (y)

## Treinamento do Classificador

Foi utilizado o modelo DecisionTreeClassifier().

Os dados foram divididos pelo método Hold-Out:

- 70% para treino
- 30% para teste

## Avaliação do Modelo

O script gera as seguintes métricas:

- acurácia
- matriz de confusão (numérica)
- matriz de confusão (visual)
- comparação entre valores reais e previstos

A acurácia obtida foi de cerca de 73,8%, valor esperado considerando o tamanho e o leve desbalanceamento do dataset.

## Previsão de Novos Casos

O código traz um exemplo de classificação para uma nova instância, construída com os mesmos atributos do conjunto original. Após o pré-processamento e alinhamento das colunas, o modelo realiza a previsão para esse novo caso.

## Como Executar

Para instalar as dependências, utilize:

```bash
pip install numpy==1.26.4 pandas==2.2.2 scikit-learn matplotlib
```

Para rodar o script:

```bash
python classificador.py
```

## Observações Finais

Este projeto ilustra todas as etapas de desenvolvimento e avaliação de um classificador baseado em Árvore de Decisão. Foram atendidos todos os requisitos: treinamento, avaliação por acurácia e matriz de confusão, além da classificação de novos exemplos.

