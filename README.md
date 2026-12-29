# 🧠 Segundo Cérebro — Machine Learning

Projeto desenvolvido como parte de uma atividade de aprendizagem, com o objetivo de construir um **segundo cérebro especializado em Machine Learning (Aprendizado de Máquina)** utilizando inteligência artificial como ferramenta de pesquisa, estudo, organização e recuperação do conhecimento.

A proposta consiste em reunir fontes confiáveis, conceitos teóricos, explicações, experimentos práticos e materiais de apoio em uma base de conhecimento estruturada, que possa ser consultada, revisada e ampliada continuamente.

O projeto utiliza o **NotebookLM** como ferramenta central para consulta e exploração das fontes, enquanto o GitHub é utilizado para documentar, organizar e versionar o conhecimento produzido.

## 🎯 Objetivos

- Compreender os fundamentos do Machine Learning.
- Estudar os principais algoritmos e suas aplicações.
- Entender as etapas de preparação, treinamento e avaliação de modelos.
- Conhecer métricas utilizadas para avaliar modelos de classificação.
- Desenvolver experimentos práticos utilizando Python e Scikit-learn.
- Utilizar inteligência artificial para apoiar a pesquisa e a aprendizagem.
- Construir uma base de conhecimento organizada, documentada e expansível.

## 📚 Conteúdos estudados

### 01. Fundamentos de Machine Learning

- Conceitos de aprendizado de máquina.
- Diferenças entre programação tradicional e Machine Learning.
- Aprendizado supervisionado, não supervisionado e por reforço.
- Dados de entrada (`X`) e rótulos (`y`).
- Treinamento e previsão de modelos.
- Estimadores, Transformers e Pipelines.
- Árvores de Decisão e Random Forest.

**Material:** [01 — Fundamentos de Machine Learning](estudos/01-fundamentos-machine-learning.md)

### 02. Preparação e processamento de dados

- Extração de características de textos.
- `CountVectorizer` e `TfidfVectorizer`.
- Separação entre treinamento e teste.
- Data Leakage.
- Pipelines de processamento e treinamento.

**Status:** Em desenvolvimento.

### 03. Avaliação de modelos de classificação

- Matriz de confusão.
- Acurácia (Accuracy).
- Precisão (Precision).
- Revocação (Recall).
- F1-Score.
- Curva ROC e ROC-AUC.
- PR-AUC.

**Material:** [03 — Métricas de Classificação](estudos/03-metricas-classificacao.md)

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

**Código:** [Detector de Spam](codigos/span-detector.py)

## 🤖 Segundo cérebro com inteligência artificial

O NotebookLM foi utilizado como ferramenta de apoio à construção da base de conhecimento especializada em Machine Learning.

A ferramenta permite consultar as fontes adicionadas, elaborar perguntas, explorar conceitos, produzir explicações e organizar informações para os estudos.

O processo de construção envolve:

1. Seleção e inclusão de fontes relacionadas ao tema.
2. Configuração de instruções para orientar o especialista.
3. Elaboração de perguntas sobre os conteúdos estudados.
4. Análise das respostas e das referências apresentadas.
5. Revisão técnica e organização do conhecimento.
6. Documentação dos resultados neste repositório.

As respostas geradas por inteligência artificial são tratadas como material de apoio e passam por revisão antes de serem incorporadas à documentação.

## 🛠️ Tecnologias e ferramentas

- **Python:** linguagem utilizada nos experimentos.
- **Scikit-learn:** biblioteca de aprendizado de máquina.
- **NotebookLM:** ferramenta de pesquisa e organização do conhecimento.
- **Git e GitHub:** versionamento e documentação do projeto.
- **Markdown:** formato utilizado para organizar os estudos.

## 📁 Organização do repositório

```text
segundo-celebro-machine-learning/
│
├── README.md
│
├── estudos/
│   ├── 01-fundamentos-machine-learning.md
│   └── 03-metricas-classificacao.md
│
├── codigos/
│   └── span-detector.py
│
├── fontes/
│   ├── fontes-textuais.md
│   └── fontes-videos.md
│
├── diretrizes/
│   └── instrucao-especialista.md
│
├── materiais/
│
└── evidencias/
```

*Observação: a estrutura será atualizada conforme novos estudos, fontes e materiais forem adicionados.*

## 🚀 Próximas etapas

- Documentar o estudo sobre preparação de dados e Data Leakage.
- Ampliar os estudos sobre algoritmos de Machine Learning.
- Explorar outros modelos de classificação.
- Desenvolver novos experimentos com conjuntos de dados mais representativos.
- Estudar técnicas de avaliação e validação de modelos.
- Organizar as fontes e evidências utilizadas na construção do segundo cérebro.

## 📌 Sobre o projeto

Este repositório faz parte de uma atividade acadêmica voltada à utilização de inteligência artificial para construção de uma base de conhecimento especializada.

Além de documentar os estudos sobre Machine Learning, o projeto busca demonstrar como ferramentas de IA podem apoiar a aprendizagem, a pesquisa e a organização do conhecimento, mantendo a revisão crítica e a validação das informações como etapas fundamentais do processo.