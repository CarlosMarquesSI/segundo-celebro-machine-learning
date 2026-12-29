# Métricas de Avaliação de Modelos de Classificação

## 1. Objetivo

Estudar as principais métricas utilizadas para avaliar modelos de classificação em Machine Learning, compreendendo como interpretar seus resultados e identificar diferentes tipos de erros.

Neste experimento, foi desenvolvido um classificador didático de e-mails utilizando Python e Scikit-learn, com o objetivo de diferenciar mensagens de Spam e mensagens legítimas.

## 2. Conceitos estudados

### Matriz de confusão

A matriz de confusão compara as classificações previstas pelo modelo com as classes reais.

- **True Positive (TP):** spam identificado corretamente como spam.
- **True Negative (TN):** e-mail legítimo identificado corretamente.
- **False Positive (FP):** e-mail legítimo classificado incorretamente como spam.
- **False Negative (FN):** spam classificado incorretamente como legítimo.

### Principais métricas

- **Accuracy:** proporção geral de classificações corretas.
- **Precision:** proporção de previsões positivas que realmente são positivas.
- **Recall:** proporção de exemplos positivos reais identificados pelo modelo.
- **F1-score:** média harmônica entre Precision e Recall.
- **ROC-AUC:** avalia a capacidade de discriminação do modelo considerando diferentes limiares de decisão.

## 3. Experimento prático

### Tecnologias utilizadas

- Python
- Scikit-learn
- TfidfVectorizer
- LogisticRegression
- Pipeline
- train_test_split

### Descrição

Foi criado um conjunto de dados sintético com 15 mensagens, divididas entre Spam (1) e Legítimo (0).

O conjunto foi dividido em treinamento e teste, utilizando 33% dos dados para teste.

O pré-processamento TF-IDF foi incorporado ao Pipeline para evitar Data Leakage durante o treinamento e a avaliação.

O algoritmo utilizado foi a Regressão Logística (Logistic Regression).

## 4. Resultados obtidos

Resultados da execução local:

| Métrica | Resultado |
|---|---:|
| Accuracy | 0.6000 |
| Precision | 0.6667 |
| Recall | 0.6667 |
| F1-score | 0.6667 |
| ROC-AUC | 0.8333 |

### Matriz de confusão

```text
[[1 1]
 [1 2]]
```

Considerando a ordem das classes `[0, 1]`:

| | Previsto legítimo | Previsto spam |
|---|---:|---:|
| Real legítimo | TN = 1 | FP = 1 |
| Real spam | FN = 1 | TP = 2 |

### Interpretação

O modelo classificou corretamente 3 das 5 mensagens presentes no conjunto de teste.

Das 3 mensagens previstas como Spam, 2 eram realmente Spam, resultando em Precision de aproximadamente 66,67%.

Das 3 mensagens que realmente eram Spam, o modelo identificou 2, resultando em Recall de aproximadamente 66,67%.

O ROC-AUC de 0.8333 indica capacidade de discriminação entre as classes nesta pequena amostra de teste, mas não representa uma taxa de acerto de 83,33%.

## 5. Limitações do experimento

Este experimento possui finalidade exclusivamente didática.

- O conjunto de dados contém apenas 15 mensagens.
- O conjunto de teste contém somente 5 mensagens.
- Os textos e rótulos são artificiais.
- Os resultados não permitem afirmar que o modelo possui bom desempenho em situações reais.
- Uma amostra pequena pode produzir métricas bastante instáveis.

Para avaliar um classificador de maneira mais confiável, seria necessário utilizar uma base de dados maior e representativa, além de técnicas adequadas de validação.

## 6. Aprendizados

Com este experimento, foi possível compreender:

1. Como interpretar uma matriz de confusão.
2. As diferenças entre Accuracy, Precision, Recall e F1-score.
3. Por que a acurácia pode ser enganosa em conjuntos desbalanceados.
4. Como utilizar ROC-AUC na avaliação de classificadores.
5. Como construir um Pipeline com TF-IDF e Regressão Logística.
6. Como executar e interpretar métricas de avaliação utilizando Scikit-learn.

## 7. Próximos passos

- Estudar ajuste do limiar de decisão (*Decision Threshold*).
- Compreender curvas ROC e Precision-Recall na prática.
- Estudar validação cruzada.
- Comparar diferentes algoritmos de classificação.
- Explorar ajuste de hiperparâmetros.