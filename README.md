# 🧠 Segundo Cérebro — Machine Learning

Projeto desenvolvido como parte de uma atividade de aprendizagem, com o objetivo de construir um segundo cérebro especializado em **Machine Learning (Aprendizado de Máquina)** utilizando inteligência artificial para pesquisar, estudar, organizar e recuperar conhecimento.

A proposta é reunir fontes confiáveis em diferentes formatos, explorar conceitos teóricos, realizar experimentos práticos e produzir materiais de estudo em uma base de conhecimento organizada.

O **NotebookLM** é utilizado como ferramenta central de consulta às fontes, enquanto o GitHub documenta e versiona os conhecimentos e materiais produzidos.

## 🎯 Objetivos

- Compreender os fundamentos de Machine Learning.
- Estudar os principais algoritmos e suas aplicações.
- Entender as etapas de preparação, treinamento e avaliação de modelos.
- Conhecer as métricas utilizadas na avaliação de modelos de classificação.
- Desenvolver experimentos práticos utilizando Python e Scikit-learn.
- Construir um notebook especialista baseado em fontes confiáveis.
- Utilizar inteligência artificial como apoio à pesquisa e à aprendizagem crítica.

## 📚 Fontes de conhecimento

As fontes foram selecionadas considerando sua relevância técnica, credibilidade e contribuição para o estudo de Machine Learning.

| Fonte | Contribuição e motivo da escolha |
|---|---|
| [Scikit-learn Documentation](https://scikit-learn.org/1.10/getting_started.html) | Documentação oficial da biblioteca, utilizada para estudar estimadores, pré-processamento, pipelines e avaliação de modelos. |
| [An Introduction to Statistical Learning](https://www.statlearning.com/) | Livro acadêmico de referência sobre fundamentos estatísticos e métodos de aprendizado de máquina, com abordagem didática e exemplos. |
| [Google Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course) | Curso educacional do Google que apresenta conceitos fundamentais de Machine Learning e exemplos práticos. |
| [StatQuest with Josh Starmer](https://www.youtube.com/@statquest) | Canal educacional que explica conceitos estatísticos e algoritmos de Machine Learning de maneira visual e didática. |
| [StatQuest — Random Forests Part 1](https://www.youtube.com/watch?v=J4Wdy0Wc_xQ) | Vídeo utilizado para aprofundar o funcionamento de Random Forest. |

Os materiais textuais e audiovisuais estão documentados em:

- [Fontes textuais](fontes/fontes-textuais.md)
- [Fontes em vídeo](fontes/fontes-videos.md)

## 🤖 Notebook especialista — NotebookLM

Foi construído um notebook especializado em Machine Learning, alimentado pelas fontes selecionadas para servir como ambiente de pesquisa e aprendizagem.

A configuração do especialista estabelece orientações para:

- Responder com base nas fontes disponíveis.
- Priorizar a precisão técnica.
- Explicar conceitos de maneira didática.
- Diferenciar conceitos semelhantes, evitando simplificações incorretas.
- Utilizar citações que permitam verificar a origem das informações.
- Identificar limitações das fontes e informações sem suporte documental.

A diretriz utilizada está disponível em:

[Instrução do especialista](diretrizes/instrucao-especialista.md)

**Acesse o notebook compartilhado:** https://notebook.google.com/notebook/ba17893b-09a7-43d2-8572-65f335767a29

## 🔎 Perguntas e respostas exploradas

Durante a construção do notebook, foram realizadas perguntas para testar a capacidade de recuperação, interpretação e explicação das fontes.

| Pergunta explorada | Síntese do conhecimento estudado | Fontes relacionadas |
|---|---|---|
| Qual é a diferença entre aprendizado supervisionado e não supervisionado? | O aprendizado supervisionado utiliza dados com rótulos conhecidos; o não supervisionado busca padrões e estruturas em dados sem rótulos fornecidos. | Google ML Crash Course e Scikit-learn. |
| Qual é a diferença entre Bagging e Random Forest? | Bagging combina modelos treinados com amostras bootstrap. Random Forest acrescenta seleção aleatória de atributos durante a construção das árvores. | StatQuest e documentação do Scikit-learn. |
| Como funciona o Out-of-Bag (OOB)? | Utiliza observações que ficaram fora das amostras bootstrap de determinadas árvores para produzir uma estimativa interna de desempenho. | Scikit-learn e material de estudo sobre Random Forest. |
| Quais métricas são utilizadas na avaliação de classificadores? | Acurácia, precisão, revocação, F1-score e ROC-AUC permitem analisar diferentes aspectos do desempenho de um classificador. | Scikit-learn e Google ML Crash Course. |

As respostas foram revisadas criticamente, considerando as explicações e referências apresentadas pelo notebook. As capturas de tela das respostas com citações podem ser consultadas na pasta [evidencias](evidencias/), após sua inclusão.

## 📖 Conteúdos estudados

### 01. Fundamentos de Machine Learning

- Conceitos fundamentais de aprendizado de máquina.
- Diferenças entre programação tradicional e Machine Learning.
- Aprendizado supervisionado, não supervisionado e por reforço.
- Dados de entrada (`X`) e rótulos (`y`).
- Treinamento e previsão de modelos.
- Estimadores, transformadores e pipelines.
- Árvores de Decisão e Random Forest.

**Material:** [Fundamentos de Machine Learning](estudos/01-fundamentos-machine-learning.md)

### 02. Preparação e processamento de dados

- Extração de características de textos.
- `CountVectorizer` e `TfidfVectorizer`.
- Separação entre treinamento e teste.
- Data Leakage.
- Pipelines de processamento e treinamento.

Os conceitos de preparação e processamento de dados também são explorados no experimento prático de classificação de mensagens.

### 03. Avaliação de modelos de classificação

- Matriz de confusão.
- Acurácia (Accuracy).
- Precisão (Precision).
- Revocação (Recall).
- F1-Score.
- Curva ROC e ROC-AUC.
- PR-AUC.

**Material:** [Métricas de Classificação](estudos/03-metricas-classificacao.md)

## 💻 Experimento prático — Detector de Spam

Foi desenvolvido um experimento introdutório de classificação de mensagens utilizando processamento de texto e aprendizado supervisionado.

**Tecnologias e métodos utilizados:**

- Python.
- Scikit-learn.
- TF-IDF para representação numérica dos textos.
- Regressão Logística para classificação.
- Pipeline para integrar processamento e treinamento.
- Separação entre treinamento e teste com `train_test_split`.

O experimento utiliza um conjunto pequeno e sintético de mensagens, criado exclusivamente para fins didáticos.

### Resultados obtidos

| Métrica | Resultado |
|---|---:|
| Acurácia | 60% |
| Precisão | 66,67% |
| Revocação | 66,67% |
| F1-Score | 66,67% |
| ROC-AUC | 0,8333 |

**Observação:** os resultados correspondem a um conjunto de teste com apenas cinco mensagens. Portanto, não representam uma avaliação confiável da capacidade de generalização do modelo em situações reais.

**Código-fonte:** [span_detector.py](codigos/span_detector.py)

## 🎓 Materiais produzidos

Como parte das atividades do notebook, foram produzidos materiais complementares para facilitar a compreensão e a revisão dos conceitos estudados.

### Guia de estudos

[📘 Guia de Estudos — Fundamentos de Machine Learning (PDF)](materiais/guia-de-estudos-machine-learning.pdf)

### Mapa mental

[🧠 Mapa Mental — Machine Learning (PNG)](materiais/mapa-mental-machine-learning.png)

### Resumo em vídeo

[🎬 Como o Machine Learning Bloqueia Seus Spams (MP4)](materiais/resumo-em-video-machine-learning.mp4)

## 🛠️ Tecnologias e ferramentas

- **Python:** linguagem utilizada nos experimentos.
- **Scikit-learn:** biblioteca de aprendizado de máquina.
- **NotebookLM:** ferramenta de pesquisa e organização do conhecimento.
- **Git:** controle de versão.
- **GitHub:** hospedagem e documentação do projeto.
- **Markdown:** organização dos estudos e documentação.

## 📁 Organização do repositório

```text
segundo-celebro-machine-learning/
│
├── README.md
├── .gitignore
│
├── codigos/
│   └── span_detector.py
│
├── diretrizes/
│   └── instrucao-especialista.md
│
├── estudos/
│   ├── 01-fundamentos-machine-learning.md
│   └── 03-metricas-classificacao.md
│
├── fontes/
│   ├── fontes-textuais.md
│   └── fontes-videos.md
│
├── materiais/
│   ├── guia-de-estudos-machine-learning.pdf
│   ├── mapa-mental-machine-learning.png
│   └── resumo-em-video-machine-learning.mp4
│
└── evidencias/
    └── capturas-de-tela-das-respostas-com-citacoes/
```

## 📌 Considerações finais

O desenvolvimento deste projeto permitiu explorar os fundamentos de Machine Learning e aplicar conceitos de aprendizado supervisionado em um experimento prático.

Além do estudo técnico, a atividade demonstrou como ferramentas de inteligência artificial podem apoiar a construção de uma base de conhecimento especializada, desde que as informações sejam verificadas, as fontes sejam consultadas e as respostas sejam analisadas criticamente.

O repositório reúne os estudos, as referências, as diretrizes do especialista, o código e os materiais produzidos durante o processo de aprendizagem.