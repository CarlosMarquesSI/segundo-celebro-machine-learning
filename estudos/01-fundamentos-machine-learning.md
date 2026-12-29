### Estudos documentados

| Nº | Tema | Conteúdo |
|---|---|---|
| 01 | Fundamentos de Machine Learning | Conceitos fundamentais, modalidades de aprendizado, estrutura dos dados, API do Scikit-learn, Pipeline, Data Leakage, Árvores de Decisão e Random Forest. |
| 02 | Preparação de Dados e Data Leakage | Em desenvolvimento. |
| 03 | Métricas de Classificação | Matriz de confusão, acurácia, precisão, revocação, F1-score e ROC-AUC. |

**Material completo:** [01 — Fundamentos de Machine Learning](estudos/01-fundamentos-machine-learning.md)





# 01. Fundamentos de Machine Learning

## Introdução

O **Aprendizado de Máquina** (*Machine Learning* — ML) é um subcampo da Ciência da Computação e da Inteligência Artificial voltado ao desenvolvimento de algoritmos e modelos capazes de identificar padrões a partir de dados.

Diferentemente da engenharia de software tradicional, baseada na implementação manual de regras lógicas, o Machine Learning utiliza métodos matemáticos e estatísticos para que os computadores aprendam relações a partir de exemplos e dados. Entre suas principais tarefas estão a classificação, a regressão e o agrupamento.

Este documento apresenta os fundamentos do Machine Learning, abordando as principais modalidades de aprendizado, a representação dos dados, a API do Scikit-learn, os métodos de *ensemble*, como o Random Forest, e boas práticas para treinamento e avaliação de modelos.

---

## 1. O que é Machine Learning e diferenças para a programação tradicional

### 1.1. Natureza do Machine Learning: treinamento vs. inferência

Existe uma distinção fundamental entre duas etapas do desenvolvimento de modelos de Machine Learning:

- **Fase de treinamento (ajuste de parâmetros):** consiste no processo de aprendizagem a partir dos dados. Pode conter componentes estocásticos (aleatórios), como a inicialização de pesos em redes neurais, a amostragem com reposição (*bootstrapping*) no Random Forest e o sorteio de lotes no Gradiente Descendente Estocástico (SGD).

- **Fase de inferência (predição):** consiste na utilização do modelo treinado para produzir previsões a partir de novos dados. Em modelos preditivos convencionais, como Regressão Logística e Random Forest, quando os parâmetros internos estão fixados, a inferência para uma mesma entrada normalmente é determinística. Entretanto, algumas arquiteturas e implementações específicas podem incorporar componentes estocásticos durante essa etapa.

O desempenho de um modelo não é infalível. Sua capacidade de realizar previsões corretas depende da qualidade dos dados, da escolha dos hiperparâmetros e de sua capacidade de **generalização**, isto é, de apresentar bons resultados em dados que não foram utilizados durante o treinamento.

Dois problemas importantes relacionados à generalização são:

- **Overfitting:** ocorre quando o modelo se ajusta excessivamente aos dados de treinamento, inclusive aos ruídos e particularidades, apresentando dificuldades para generalizar.
- **Underfitting:** ocorre quando o modelo não consegue aprender adequadamente os padrões presentes nos dados, apresentando desempenho insatisfatório até mesmo no treinamento.

### 1.2. Comparação de paradigmas

**Programação tradicional:**

- Fluxo: `Regras escritas manualmente + Dados de entrada → Respostas`.
- O desenvolvedor analisa o problema e implementa manualmente as regras e condições necessárias para produzir os resultados.
- Limitação: em problemas com muitos atributos, relações complexas ou padrões difíceis de descrever explicitamente, a implementação manual pode se tornar trabalhosa e difícil de manter.

**Machine Learning (aprendizado supervisionado):**

- Fluxo: `Dados de entrada (X) + Rótulos/alvos (y) → Modelo treinado`.
- O algoritmo recebe exemplos acompanhados das respostas esperadas e ajusta seus parâmetros por meio do método `.fit()`.
- Após o treinamento, o modelo pode realizar novas previsões utilizando métodos como `.predict(X)`.

*Nota: o contraste entre os dois paradigmas é uma contextualização conceitual. A interface de estimadores com métodos como `.fit()` e `.predict()` é apresentada na documentação do Scikit-learn.*

---

## 2. Principais categorias de aprendizado

O Machine Learning possui diferentes modalidades de aprendizado, que variam conforme a estrutura dos dados e a presença ou ausência de supervisão.

| Categoria | Dados de treinamento | Objetivo principal | Exemplo de aplicação |
|---|---|---|---|
| **Aprendizado Supervisionado** | Matriz de atributos (X) e vetor de alvos (y) | Aprender uma relação entre entradas e respostas esperadas para realizar previsões. | Detecção de spam, diagnóstico médico e previsão de vendas. |
| **Aprendizado Não Supervisionado** | Matriz de atributos (X) | Identificar estruturas, padrões e agrupamentos sem utilizar rótulos conhecidos. | Segmentação de clientes e redução de dimensionalidade (PCA). |
| **Aprendizado por Reforço** | Agente, ambiente, estados, ações e recompensas | Aprender uma política de ações que maximize a recompensa acumulada. | Robótica, jogos e sistemas de tomada de decisão. |

**Observação:** a explicação sobre aprendizado por reforço é uma complementação conceitual, pois as fontes principais utilizadas neste estudo concentram-se no aprendizado supervisionado e não supervisionado.

---

## 3. Estrutura dos dados: entrada (X) e rótulos (y)

No aprendizado supervisionado, os dados são organizados de maneira que cada amostra possua um conjunto de atributos e uma resposta esperada.

A matriz de atributos pode ser representada por:

\[
X \in \mathbb{R}^{n_{\text{samples}} \times n_{\text{features}}}
\]

O vetor de alvos possui uma dimensão correspondente à quantidade de amostras:

\[
y \in \mathcal{Y}^{n_{\text{samples}}}
\]

O conjunto \(\mathcal{Y}\) representa o espaço de valores possíveis dos alvos. Na classificação, pode representar um conjunto de classes; na regressão, normalmente representa valores numéricos.

### Representação ilustrativa

```text
                  Atributos (Features - Colunas)
              Feature_1   Feature_2   Feature_3
             ┌───────────┬───────────┬───────────┐
Amostra 1    │    0.5    │   15.0    │    1.0    │ → y₁ = 0
Amostra 2    │    2.1    │    8.5    │    0.0    │ → y₂ = 1
Amostra 3    │    1.2    │   12.3    │    1.0    │ → y₃ = 0
             └───────────┴───────────┴───────────┘
```

### 3.1. Matriz de atributos (X)

- É uma matriz bidimensional.
- As **linhas** representam as amostras (*n_samples*).
- As **colunas** representam os atributos ou variáveis (*n_features*).

Em algoritmos não supervisionados, como K-Means e PCA, normalmente utiliza-se a matriz X sem um vetor de rótulos y.

### 3.2. Vetor de alvos (y)

É a estrutura que armazena a resposta esperada para cada amostra do conjunto de treinamento supervisionado.

- **Regressão:** y armazena valores numéricos contínuos, como preços de imóveis ou temperaturas.
- **Classificação:** y armazena rótulos discretos, como `0` para e-mail legítimo e `1` para spam.

---

## 4. API do Scikit-learn: estimadores, transformadores e métodos

A biblioteca Scikit-learn utiliza uma API organizada em torno da abstração de **estimadores** (*Estimators*).

### 4.1. Estimadores (*Estimators*)

Um estimador é um objeto que implementa uma interface de aprendizagem, normalmente por meio do método `.fit()`.

A API possui diferentes tipos de estimadores:

**Transformadores (*Transformers*):**

São estimadores especializados em pré-processamento e transformação dos dados.

Exemplos:

- `StandardScaler`: realiza a padronização dos atributos.
- `TfidfVectorizer`: transforma documentos de texto em representações numéricas utilizando TF-IDF.

**Estimadores preditivos:**

São utilizados para realizar previsões, como classificação e regressão.

Exemplos:

- `LogisticRegression`: classificador baseado em regressão logística.
- `RandomForestClassifier`: classificador baseado em um conjunto de árvores de decisão.

A presença dos métodos depende da funcionalidade de cada estimador:

- Nem todo estimador possui `predict()`.
- Nem todo estimador possui `transform()`.
- Transformadores implementam `transform()` e normalmente também `fit()`.
- Estimadores preditivos implementam `predict()` quando essa funcionalidade é aplicável.

### 4.2. Métodos de pré-processamento: `fit()`, `transform()` e `fit_transform()`

Os principais métodos utilizados pelos transformadores são:

**`fit(X)`**

Calcula e armazena os parâmetros necessários para realizar a transformação.

Exemplos:

- `StandardScaler`: calcula média e desvio padrão.
- `TfidfVectorizer`: aprende o vocabulário e os pesos IDF dos documentos.

**`transform(X)`**

Aplica aos dados a transformação utilizando os parâmetros aprendidos anteriormente.

**`fit_transform(X)`**

Combina o aprendizado dos parâmetros e a transformação dos dados em uma única operação.

No fluxo convencional de treinamento e teste:

1. Aplica-se `fit_transform()` aos dados de treinamento.
2. Aplica-se `transform()` aos dados de validação ou teste.
3. Os parâmetros aprendidos durante o treinamento são reutilizados nas outras divisões.

Essa separação é importante para evitar que informações dos dados de teste influenciem o pré-processamento realizado durante o treinamento.

---

## 5. Pipelines e prevenção contra Data Leakage

### 5.1. O papel do `train_test_split` e do `Pipeline`

O **Data Leakage** (vazamento de dados) ocorre quando informações que deveriam permanecer exclusivas dos conjuntos de validação ou teste acabam influenciando o treinamento do modelo.

Duas ferramentas importantes para organizar o processo são:

**`train_test_split`:**

- Realiza a divisão dos dados em subconjuntos de treinamento e teste.
- Permite definir a proporção entre os conjuntos.
- Pode utilizar parâmetros como `random_state` para reproduzir a divisão e `stratify` para preservar a proporção das classes em problemas de classificação.

O `train_test_split` não impede sozinho o Data Leakage. Se o pré-processamento for realizado sobre todo o conjunto de dados antes da divisão, informações do teste podem contaminar o treinamento.

**`Pipeline`:**

- Encadeia etapas de pré-processamento e um estimador final.
- Organiza a execução das operações em uma sequência.
- Quando utilizado corretamente após a divisão dos dados, permite que os transformadores sejam ajustados exclusivamente com os dados de treinamento.

**Validação cruzada (`cross_validate`):**

Quando um Pipeline é utilizado durante a validação cruzada, cada divisão (*fold*) realiza seu próprio ajuste dos transformadores com os dados de treinamento daquela iteração.

### 5.2. Limitações do Pipeline

O Pipeline é uma ferramenta importante para reduzir o risco de Data Leakage, mas não elimina todos os possíveis vazamentos.

O problema ainda pode ocorrer quando:

1. O desenvolvedor realiza transformações globais, como normalização, imputação de valores ausentes ou seleção de atributos, antes da divisão dos dados.
2. Um transformador personalizado é implementado incorretamente e utiliza informações que não deveriam estar disponíveis durante o treinamento.
3. Informações futuras ou variáveis relacionadas ao alvo são utilizadas indevidamente na construção dos atributos.

Portanto, a prevenção contra Data Leakage depende tanto da utilização correta das ferramentas quanto da organização adequada do processo de preparação dos dados.

---

## 6. Algoritmos de classificação: Árvores de Decisão vs. Random Forest

### 6.1. Árvores de Decisão: estrutura, overfitting e variância

Árvores de Decisão são algoritmos não paramétricos capazes de capturar relações complexas e não lineares entre os atributos e as respostas.

Elas não são intrinsecamente imprecisas. Uma árvore suficientemente complexa pode memorizar grande parte ou até mesmo a totalidade do conjunto de treinamento, dependendo das características dos dados.

Entretanto, árvores muito profundas ou sem restrições podem apresentar:

- **Alta variância:** pequenas alterações nos dados podem produzir estruturas diferentes.
- **Overfitting:** o modelo pode aprender particularidades e ruídos do treinamento, prejudicando sua capacidade de generalização.

Por esse motivo, parâmetros como profundidade máxima (`max_depth`) e quantidade mínima de amostras por divisão (`min_samples_split`) podem ser utilizados para controlar a complexidade da árvore.

### 6.2. O algoritmo Random Forest

O **Random Forest** (Floresta Aleatória) é um método de *ensemble learning* que combina múltiplas árvores de decisão.

Uma das suas principais características é utilizar técnicas de **Bagging** (*Bootstrap Aggregating*) para reduzir a variância das árvores individuais.

Seu funcionamento pode ser compreendido em três etapas:

**1. Amostragem Bootstrap**

O algoritmo gera diferentes amostras de treinamento por meio de amostragem aleatória com reposição (*with replacement*).

Isso significa que uma mesma observação pode aparecer mais de uma vez na amostra utilizada para construir determinada árvore.

**2. Seleção aleatória de atributos (*Feature Randomness*)**

Durante a construção das árvores, o algoritmo considera subconjuntos aleatórios de atributos para encontrar divisões.

Essa estratégia ajuda a reduzir a correlação entre as árvores, aumentando a diversidade do conjunto.

**3. Predição por votação de maioria (*Majority Vote*)**

Na classificação, cada árvore realiza uma previsão para a nova amostra.

A classe que recebe a maior quantidade de votos é selecionada como resultado final.

### Representação do processo

```text
                  [ Nova Amostra X ]
                          |
          ┌───────────────┼───────────────┐
          |               |               |
          ▼               ▼               ▼
     [Árvore 1]      [Árvore 2]      [Árvore 3]
          |               |               |
       Voto:            Voto:           Voto:
       Spam             Spam          Não-Spam
          |               |               |
          └───────────────┼───────────────┘
                          |
                          ▼
               [Votação de Maioria]
                          |
                          ▼
                 Resultado: SPAM
```

### 6.3. Erro Out-of-Bag (OOB)

Durante o processo de *bootstrapping*, aproximadamente um terço das amostras originais de treinamento fica de fora de cada amostra Bootstrap individual.

Essas observações são chamadas de **Out-of-Bag (OOB)**.

Elas podem ser utilizadas para avaliar o desempenho do modelo sem que a árvore tenha sido treinada diretamente com aquelas observações.

**Estimativa interna OOB:**

- Permite estimar internamente o desempenho de generalização do Random Forest.
- Pode dispensar um conjunto de validação separado em determinadas situações.
- É uma alternativa prática para obter uma estimativa de desempenho durante o treinamento.

**Limitações da avaliação OOB:**

A estimativa OOB possui limitações. Por exemplo, em dados temporais, amostras não são necessariamente independentes e a avaliação pode não representar adequadamente a capacidade de prever o futuro.

Em situações que exigem avaliação rigorosa, é importante manter um conjunto de teste independente.

**Diferença entre avaliação e ajuste de hiperparâmetros:**

O erro OOB é uma métrica de avaliação interna. Ele não ajusta automaticamente os hiperparâmetros do algoritmo.

Para procurar configurações melhores, podem ser utilizadas ferramentas como:

- `GridSearchCV`
- `RandomizedSearchCV`

---

## 7. Exemplo prático em Python com Scikit-learn

O exemplo abaixo demonstra um fluxo de classificação utilizando o conjunto de dados Iris.

São utilizados:

- `train_test_split` para separar treinamento e teste.
- `StandardScaler` para padronizar os atributos.
- `LogisticRegression` para realizar a classificação.
- `Pipeline` para organizar o pré-processamento e o treinamento.
- `accuracy_score` para avaliar o resultado.

```python
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

# 1. Carregar o dataset Iris
X, y = load_iris(return_X_y=True)

# 2. Divisão em treinamento (75%) e teste (25%)
# stratify=y preserva a proporção das classes
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# 3. Construção do Pipeline
pipeline = make_pipeline(
    StandardScaler(),
    LogisticRegression(random_state=42)
)

# 4. Treinamento
pipeline.fit(X_train, y_train)

# 5. Predição
previsoes = pipeline.predict(X_test)

# 6. Avaliação
acuracia = accuracy_score(y_test, previsoes)

print(f"Acurácia obtida no conjunto de teste: {acuracia:.2f}")
```

**Observação:** o código demonstra a estrutura de treinamento e avaliação. O valor da acurácia deve ser obtido executando o código no ambiente Python.

---

## 8. Aplicações reais de Machine Learning

O Machine Learning possui aplicações em diferentes setores e áreas do conhecimento.

**Filtros de spam e segurança digital**

Modelos de classificação podem identificar mensagens indesejadas ou potencialmente maliciosas utilizando informações como frequência de palavras e características dos e-mails.

**Diagnóstico médico assistido**

Modelos de classificação e visão computacional podem auxiliar profissionais na identificação de padrões em exames e imagens médicas.

**Sistemas de recomendação**

Algoritmos de agrupamento e filtragem colaborativa podem ser utilizados para personalizar conteúdos em plataformas de streaming e comércio eletrônico.

**Processamento de Linguagem Natural (NLP)**

Técnicas de representação textual permitem transformar documentos em estruturas numéricas para tarefas como análise de sentimentos, classificação de textos e processamento de linguagem.

---

## 9. Erros conceituais comuns

1. **Assumir que toda inferência é estritamente determinística:** modelos convencionais com parâmetros fixados normalmente produzem as mesmas previsões para entradas idênticas, mas algumas arquiteturas podem incorporar componentes estocásticos durante a inferência.

2. **Exigir y em todo método `.fit()`:** o argumento y não é obrigatório para todos os estimadores. Em algoritmos não supervisionados, como K-Means e PCA, o ajuste pode ser realizado utilizando apenas X.

3. **Confundir estimadores com transformadores:** transformadores também são estimadores. A presença de `predict()` ou `transform()` depende da especialização funcional do objeto.

4. **Atribuir ao `train_test_split` a prevenção automática de Data Leakage:** essa função apenas separa os dados. A prevenção depende da organização correta do pré-processamento e do treinamento, utilizando ferramentas como Pipeline.

5. **Considerar a avaliação OOB infalível:** a estimativa OOB é útil para avaliação interna, mas possui limitações e não substitui necessariamente uma avaliação independente.

6. **Acreditar que árvores de decisão sempre apresentam baixo desempenho:** árvores podem aprender padrões complexos, mas árvores muito profundas podem sofrer overfitting e apresentar alta variância.

---

## 10. Resumo dos principais aprendizados

- Machine Learning utiliza algoritmos que ajustam parâmetros a partir de dados para identificar padrões e realizar previsões.
- O treinamento pode apresentar componentes estocásticos, enquanto modelos preditivos convencionais normalmente produzem inferências determinísticas quando seus parâmetros estão fixados.
- No **Aprendizado Supervisionado**, utiliza-se a matriz X e o vetor y. No **Aprendizado Não Supervisionado**, trabalha-se normalmente apenas com a matriz X.
- Na API do Scikit-learn, a categoria **Estimador** engloba diferentes objetos, incluindo transformadores e estimadores preditivos.
- Os métodos `fit()`, `transform()` e `fit_transform()` são fundamentais para o pré-processamento e devem ser utilizados respeitando a separação entre treinamento e teste.
- O `train_test_split` separa os dados, enquanto o `Pipeline` organiza as etapas de pré-processamento e treinamento, ajudando a prevenir Data Leakage quando utilizado corretamente.
- O **Random Forest** combina árvores de decisão utilizando amostragem Bootstrap, seleção aleatória de atributos e agregação das previsões.
- O erro **Out-of-Bag (OOB)** permite estimar internamente o desempenho do Random Forest, mas possui limitações e não substitui necessariamente uma avaliação independente.

---

## Referências utilizadas

1. **Getting Started — Scikit-learn Documentation.** Documentação oficial da biblioteca Scikit-learn. Versão indicada nas fontes do notebook: 1.10.0.
2. **Machine Learning Crash Course — Google for Developers.** Material educacional do Google sobre fundamentos de Machine Learning, classificação, regressão e preparação de dados.
3. **StatQuest with Josh Starmer — Random Forests Part 1: Building, Using and Evaluating.** Material educativo sobre árvores de decisão, Bootstrap, Bagging, Random Forest e avaliação Out-of-Bag.

*Nota sobre as referências: os títulos foram preservados conforme identificados nas fontes do notebook. Os endereços individuais não foram incluídos porque não estavam disponíveis no material fornecido para esta revisão.*

---

## Declaração de limitações das fontes

- **Aprendizado por Reforço:** as fontes principais do notebook concentram-se no aprendizado supervisionado e não supervisionado. A apresentação do aprendizado por reforço é uma complementação conceitual.
- **Programação Tradicional vs. Machine Learning:** o contraste entre os paradigmas é uma contextualização geral da Ciência da Computação. As fontes do notebook sustentam principalmente os conceitos e as interfaces técnicas da biblioteca Scikit-learn e os fundamentos apresentados pelo Google Machine Learning Crash Course.