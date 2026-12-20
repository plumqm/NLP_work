import time

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

from corpus import dump, read
from experiment import score

a = time.perf_counter()
fit, val = read("fit"), read("valid")
v = TfidfVectorizer(analyzer="char", ngram_range=(1, 3), min_df=2, max_features=150000)
X = v.fit_transform([s for row in fit for s in row[:2]])
A = X[0::2]
B = X[1::2]
from scipy.sparse import hstack

Z = hstack([abs(A - B), A.multiply(B)]).tocsr()
clf = LinearSVC(class_weight="balanced", random_state=2026).fit(Z, [r[2] for r in fit])
X = v.transform([s for row in val for s in row[:2]])
prob = clf.decision_function(
    hstack([abs(X[0::2] - X[1::2]), X[0::2].multiply(X[1::2])]).tocsr()
)
m = score([r[2] for r in val], prob)
m["elapsed_seconds"] = round(time.perf_counter() - a, 2)
dump("results/svm_valid.json", m)
import joblib

joblib.dump((v, clf), "models/svm.joblib")
print(m)
