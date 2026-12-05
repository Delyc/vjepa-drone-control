import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, balanced_accuracy_score

train = torch.load(
    "analysis/train_embeddings.pt",
    map_location="cpu"
)

val = torch.load(
    "analysis/val_embeddings.pt",
    map_location="cpu"
)

for name in ["encoder", "probe"]:

    print(f"\n--- {name.upper()} ---")

    X_train = train[name].numpy()
    X_val = val[name].numpy()

    for task in ["gesture", "speed"]:

        y_train = train[task].numpy()
        y_val = val[task].numpy()

        classifier = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=1.0,
                max_iter=2000,
                random_state=42
            )
        )

        classifier.fit(X_train, y_train)

        train_pred = classifier.predict(X_train)
        val_pred = classifier.predict(X_val)

        print(f"\n{task.upper()}")

        print(f"Train accuracy: "
              f"{accuracy_score(y_train, train_pred):.2%}")

        print(f"Validation accuracy: "
              f"{accuracy_score(y_val, val_pred):.2%}")

        print(f"Balanced validation accuracy: "
              f"{balanced_accuracy_score(y_val, val_pred):.2%}")