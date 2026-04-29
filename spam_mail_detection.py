import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_iris
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression

print("\n EMAIL SPAM DETECTION SYSTEM ")


url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
df = pd.read_csv(url, sep="\t", header=None)
df.columns = ["label", "text"]

print("\n📊 Data Preview:")
print(df.head())


def clean_text(t):
    t = t.lower()
    t = re.sub(r"[^a-zA-Z\s]", " ", t)
    return t

df["clean_text"] = df["text"].apply(clean_text)

vectorizer = CountVectorizer(max_features=1000)
X = vectorizer.fit_transform(df["clean_text"]).toarray()
y = (df["label"] == "spam").astype(int).values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

models = {
    "Naive Bayes": MultinomialNB(),
    "Random Forest": RandomForestClassifier(),
    "Decision Tree": DecisionTreeClassifier(),
    "KNN": KNeighborsClassifier(),
    "Logistic Regression": LogisticRegression(max_iter=1000)
}

results = {}

print("\nTraining ML Models...\n")
for name, model in models.items():
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    results[name] = acc
    print(name, ":", acc)


X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1,1)
X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.float32).view(-1,1)

input_size = X.shape[1]
loss_fn = nn.BCELoss()


class ANN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
    def forward(self,x):
        return self.fc(x)

ann = ANN()
opt = optim.Adam(ann.parameters(), lr=0.001)

for _ in range(5):
    opt.zero_grad()
    out = ann(X_train_t)
    loss = loss_fn(out, y_train_t)
    loss.backward()
    opt.step()

results["ANN"] = accuracy_score(y_test, (ann(X_test_t).detach().numpy()>0.5))

class RNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.rnn = nn.RNN(input_size, 64, batch_first=True)
        self.fc = nn.Linear(64,1)
        self.sig = nn.Sigmoid()
    def forward(self,x):
        x = x.unsqueeze(1)
        out,_ = self.rnn(x)
        return self.sig(self.fc(out[:,-1,:]))

rnn = RNN()
opt = optim.Adam(rnn.parameters(), lr=0.001)

for _ in range(5):
    opt.zero_grad()
    out = rnn(X_train_t)
    loss = loss_fn(out, y_train_t)
    loss.backward()
    opt.step()

results["RNN"] = accuracy_score(y_test, (rnn(X_test_t).detach().numpy()>0.5))


class LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size, 64, batch_first=True)
        self.fc = nn.Linear(64,1)
        self.sig = nn.Sigmoid()
    def forward(self,x):
        x = x.unsqueeze(1)
        out,_ = self.lstm(x)
        return self.sig(self.fc(out[:,-1,:]))

lstm = LSTM()
opt = optim.Adam(lstm.parameters(), lr=0.001)

for _ in range(5):
    opt.zero_grad()
    out = lstm(X_train_t)
    loss = loss_fn(out, y_train_t)
    loss.backward()
    opt.step()

results["LSTM"] = accuracy_score(y_test, (lstm(X_test_t).detach().numpy()>0.5))

print("\nModel Accuracies:")
for k,v in results.items():
    print(k,":",v)

best_model_name = max(results, key=results.get)
best_model = models.get(best_model_name, list(models.values())[0])

print("\n📧 Email Checker")
email = input("Enter Email: ").strip()
message = input("Enter Message: ").strip()

pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'

is_valid = re.match(pattern, email)
has_domain = "@" in email and "." in email.split("@")[-1]

if not is_valid or not has_domain:
    print("\n🚨 SPAM (Invalid Email - No Domain)")
else:
    print("\n✅ Valid Email")
    msg_clean = clean_text(message)
    vec = vectorizer.transform([msg_clean]).toarray()
    pred = best_model.predict(vec)[0]
    print("🚨 SPAM MESSAGE" if pred==1 else "✅ SAFE MESSAGE")


names = list(results.keys())
vals = list(results.values())

fig, ax = plt.subplots()
def update(i):
    ax.clear()
    ax.plot(names[:i+1], vals[:i+1], marker='o')
    ax.set_ylim(0,1)
    ax.set_title("Accuracy Animation")
    plt.xticks(rotation=30)

animation.FuncAnimation(fig, update, frames=len(names))
plt.show()


fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
x = np.arange(len(vals))
y_rand = np.random.rand(len(vals))
z = vals

ax.scatter(x,y_rand,z)
for i,name in enumerate(names):
    ax.text(x[i],y_rand[i],z[i],name)

plt.title("3D Accuracy")
plt.show()

iris = load_iris()
Xi = iris.data
yi = iris.target

scaler = StandardScaler()
Xi = scaler.fit_transform(Xi)

Xi_tr, Xi_te, yi_tr, yi_te = train_test_split(Xi, yi, test_size=0.2)

rf = RandomForestClassifier()
rf.fit(Xi_tr, yi_tr)

pred = rf.predict(Xi_te)
print("\nIris Accuracy:", accuracy_score(yi_te,pred))
print(classification_report(yi_te,pred))


plt.figure()
plt.scatter(Xi[:,0],Xi[:,1],c=yi)
plt.title("Iris 2D")
plt.show()


fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(Xi[:,0],Xi[:,1],Xi[:,2],c=yi)
plt.title("Iris 3D")
plt.show()