import pandas as pd
import joblib, os
from sklearn.ensemble   import RandomForestRegressor
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.metrics    import mean_squared_error
from math               import sqrt
import matplotlib.pyplot as plt

def train_model(trials_csv: str, model_out: str):
    # 1. load data
    df = pd.read_csv(trials_csv)
    print(df)
    # 2. features & target
    X = df[["initial_size"]]
    y = df["moves"]

    # 3. train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 4. fit regressor
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    train_sizes, train_scores, test_scores = learning_curve(
        rf, X, y,
        train_sizes=[0.1,0.3,0.5,0.7,1.0],
        cv=5,
        scoring="neg_mean_squared_error",
        shuffle=True,
        random_state=42
    )
    train_rmse = [sqrt(-s.mean()) for s in train_scores]
    test_rmse  = [sqrt(-s.mean()) for s in test_scores]

    plt.figure()
    plt.plot(train_sizes, train_rmse, "o-", label="Train RMSE")
    plt.plot(train_sizes, test_rmse,  "s-", label="Test RMSE")
    plt.xlabel("Fraction of training data")
    plt.ylabel("RMSE")
    plt.title("Learning Curve")
    plt.legend()
    plt.grid(True)
    plt.savefig("figures/learning_curve.png")

    # 5. evaluate
    preds = rf.predict(X_test)
    mse  = mean_squared_error(y_test, preds)   # default returns MSE
    rmse = sqrt(mse)                           # take the root
    print(f"Test RMSE: {rmse:.2f} moves")
    out_dir = os.path.dirname(model_out)
    os.makedirs(out_dir, exist_ok=True)
    joblib.dump(rf, model_out)
    print(f"Model saved to {model_out}")
    # 6. save model
    joblib.dump(rf, model_out)
    print(f"Model saved to {model_out}")

if __name__ == "__main__":
    train_model(
        trials_csv = "data/trials.csv",               # <-- no "../"
        model_out  = "data/models/estimator.pkl"      # <-- no "../"
    )

    