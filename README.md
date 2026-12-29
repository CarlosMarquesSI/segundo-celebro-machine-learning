# 🧠 Segundo Cérebro — Machine Learning

Projeto de estudos desenvolvido com o objetivo de construir uma base de conhecimento organizada sobre **Machine Learning (Aprendizado de Máquina)**, utilizando inteligência artificial como ferramenta de pesquisa, aprendizagem e organização do conhecimento.

A proposta é reunir conceitos teóricos, fontes de estudo, experimentos práticos e materiais de apoio em um único repositório, criando uma base de conhecimento que possa ser consultada e ampliada continuamente.

## Objetivos

- Compreender os fundamentos do Machine Learning.
- Estudar os principais algoritmos e suas aplicações.
- Entender as etapas de preparação, treinamento e avaliação de modelos.
- Conhecer métricas utilizadas para avaliar modelos de classificação.
- Desenvolver experimentos práticos utilizando Python e Scikit-learn.
- Organizar e documentar o conhecimento adquirido durante os estudos.

## Conteúdos estudados

### Fundamentos de Machine Learning

- Conceitos de aprendizado de máquina.
- Diferenças entre programação tradicional e Machine Learning.
- Aprendizado supervisionado.
- Dados de entrada (`X`) e rótulos (`y`).
- Treinamento e previsão de modelos.

### Preparação e processamento de dados

- Extração de características de textos.
- `CountVectorizer` e `TfidfVectorizer`.
- Separação entre treinamento e teste.
- Data Leakage.
- Pipelines de processamento e treinamento.

### Avaliação de modelos de classificação

- Matriz de confusão.
- Acurácia (Accuracy).
- Precisão (Precision).
- Revocação (Recall).
- F1-Score.
- Curva ROC e ROC-AUC.
- PR-AUC.

## 💻 Experimento prático

### Detector de Spam

Foi desenvolvido um experimento introdutório de classificação de mensagens, utilizando técnicas de processamento de texto e aprendizado supervisionado.

**Tecnologias e métodos utilizados:**

- Python.
- Scikit-learn.
- TF-IDF para representação numérica dos textos.
- Regressão Logística para classificação.
- Pipeline para integrar o processamento e o treinamento.

O experimento utiliza um conjunto pequeno e sintético de mensagens, criado exclusivamente para fins didáticos.

**Resultados obtidos no experimento:**

| Métrica | Resultado |
|---|---:|
| Acurácia | 60% |
| Precisão | 66,67% |
| Revocação | 66,67% |
| F1-Score | 66,67% |
| ROC-AUC | 0,8333 |

> **Observação:** os resultados são referentes a um conjunto de teste com apenas cinco mensagens. Portanto, não representam uma avaliação confiável da capacidade de generalização do modelo em situações reais.

## 🛠️ Tecnologias utilizadas

- **Python:** linguagem utilizada nos experimentos.
- **Scikit-learn:** biblioteca de aprendizado de máquina.
- **Git e GitHub:** versionamento e documentação do projeto.
- **Gemini Notebook:** ferramenta de apoio à pesquisa, organização e construção do conhecimento.

## 📁 Organização do repositório

```text
segundo-celebro-machine-learning/
│
├── README.md
│
├── estudos/
│   └── 03-metricas-classificacao.md
│
├── codigos/
│   └── span-detector.py
│
├── fontes/
│   ├── fontes-textuais.md
│   └── fontes-videos.md
│
├── materiais/
│
├── evidencias/
│
└── diretrizes/
    └── instrucao-especialista.md
```

## 🚀 Próximas etapas

- Ampliar os estudos sobre algoritmos de Machine Learning.
- Explorar outros modelos de classificação.
- Desenvolver novos experimentos com conjuntos de dados mais representativos.
- Estudar técnicas de avaliação e validação de modelos.
- Documentar novas descobertas e aplicações práticas.

## 📌 Sobre o projeto

Este repositório faz parte de uma atividade