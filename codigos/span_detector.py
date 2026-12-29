from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

# 1. Dataset didático e sintético: 15 e-mailspp
emails = [
    "Ganhe dinheiro fácil e rápido clicando aqui agora mesmo",
    "Reunião sobre a entrega do projeto amanhã às 14 horas",
    "Oferta imperdível compre seu carro novo com desconto exclusivo",
    "Por favor envie o relatório de vendas referente ao mês passado",
    "Trabalhe em casa faturando milhares de reais por dia sem esforço",
    "Segue em anexo o arquivo com a ata da nossa reunião semanal",
    "Prêmio em dinheiro aguardando a confirmação dos seus dados bancários",
    "Você poderia confirmar se recebeu a proposta comercial atualizada?",
    "Promoção por tempo limitado não perca essa oportunidade incrível de compra",
    "Lembrete para realizar a revisão do código fonte do sistema",
    "Crédito aprovado solicite seu empréstimo sem consulta ao serasa",
    "Qual é o horário do nosso treinamento de aprendizado de máquina?",
    "Ganhe um voucher grátis de viagem respondendo a esta pesquisa rápida",
    "A apresentação do novo cliente foi reagendada para a próxima terça",
    "Bônus exclusivo liberado faça seu cadastro para resgatar o valor"
]

# 1 = Spam | 0 = Legítimo
labels = [
    1, 0, 1, 0, 1,
    0, 1, 0, 1, 0,
    1, 0, 1, 0, 1
]

# 2. Divisão entre treino e teste
X_train, X_test, y_train, y_test = train_test_split(
    emails,
    labels,
    test_size=0.33,
    random_state=42,
    stratify=labels
)

# 3. Pipeline: TF-IDF + Regressão Logística
pipeline = make_pipeline(
    TfidfVectorizer(),
    LogisticRegression(random_state=42)
)

pipeline.fit(X_train, y_train)

# 4. Predições
y_pred = pipeline.predict(X_test)
y_proba = pipeline.predict_proba(X_test)[:, 1]

# 5. Métricas
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

tn, fp, fn, tp = cm.ravel()

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)
roc_auc = roc_auc_score(y_test, y_proba)

# 6. Resultados
print("=== MATRIZ DE CONFUSÃO ===")
print(cm)
print(f"TN: {tn} | FP: {fp}")
print(f"FN: {fn} | TP: {tp}")

print("\n=== MÉTRICAS DE DESEMPENHO ===")
print(f"Acurácia:  {acc:.4f}")
print(f"Precisão:  {prec:.4f}")
print(f"Revocação: {rec:.4f}")
print(f"F1-Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

print("\n=== RELATÓRIO DE CLASSIFICAÇÃO ===")
print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Legítimo (0)", "Spam (1)"],
    zero_division=0
))
