"""Does Cortex2045 match logistic regression on flat data (linear skip)?"""
import random
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from cortex2045 import Cortex2045

d = load_breast_cancer()
X, y = d.data.astype(float), d.target.astype(float)
Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.4,
                                        random_state=0, stratify=y)
Xva, Xte, yva, yte = train_test_split(Xtmp, ytmp, test_size=0.5,
                                      random_state=0, stratify=ytmp)
sc = StandardScaler().fit(Xtr)
Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)

net = Cortex2045(Xtr.shape[1])
r = random.Random(0)
order = list(range(len(Xtr)))
for _ in range(8):
    r.shuffle(order)
    for i in order:
        net.step(Xtr[i])
        net.learn(ytr[i])
acc = np.mean([net.predict(x) == yy for x, yy in zip(Xte, yte)])
kinds = [e.kind for e in net.experts]
print(f"Cortex2045 breast test={acc:.4f} experts={kinds}")

lr = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
print(f"logreg     breast test={np.mean(lr.predict(Xte) == yte):.4f}")