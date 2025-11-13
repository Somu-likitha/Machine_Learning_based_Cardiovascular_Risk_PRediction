from flask import Flask, render_template, request, redirect, url_for, session
import joblib, os, json, pandas as pd

app = Flask(__name__)
app.secret_key = 'your_secret_key'

# ------------------ Configuration ------------------
MODELS_DIR = "models"
STATIC_IMG_DIR = "static/images"

# Load model summaries and pipelines
with open(os.path.join(MODELS_DIR, "training_summary.json"), "r") as f:
    TRAIN_SUMMARY = json.load(f)

clev_pipeline = joblib.load(os.path.join(MODELS_DIR, "cleveland_pipeline.joblib"))
fram_pipeline = joblib.load(os.path.join(MODELS_DIR, "framingham_pipeline.joblib"))

# ------------------ Prediction Helper ------------------
def run_pipeline_predict(pipeline_obj, input_dict):
    """Run prediction pipeline for given input dict."""
    features = pipeline_obj["features"]
    df = pd.DataFrame([[float(input_dict.get(f, 0.0)) for f in features]], columns=features)

    poly = pipeline_obj["poly"]
    scaler = pipeline_obj["scaler"]
    model = pipeline_obj["model"]

    X_poly = poly.transform(df)
    X_scaled = scaler.transform(X_poly)

    proba = model.predict_proba(X_scaled)[0][1]
    pred = int(model.predict(X_scaled)[0])
    return pred, float(proba)

# ------------------ Routes ------------------
@app.route("/")
def home():
    return redirect(url_for("login"))

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        session["logged_in"] = True
        return redirect(url_for("cleveland_input"))
    return render_template("login.html", logged_in=False)

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))

@app.route("/about")
def about():
    if not session.get("logged_in"):
        return redirect(url_for("login"))
    return render_template("about.html", summary=TRAIN_SUMMARY, logged_in=True)

# ------------------ Step 1: Cleveland Form ------------------
@app.route("/cleveland", methods=["GET", "POST"])
def cleveland_input():
    if not session.get("logged_in"):
        return redirect(url_for("login"))

    clev_features = clev_pipeline["features"]

    if request.method == "POST":
        clev_data = {f: request.form.get(f, 0.0) for f in clev_features}
        clev_pred, clev_proba = run_pipeline_predict(clev_pipeline, clev_data)

        session["clev_pred"] = clev_pred
        session["clev_proba"] = clev_proba

        status = "⚠️ High Immediate Risk" if clev_pred == 1 else "✅ Low Immediate Risk"
        next_step = clev_pred == 0  # Only proceed if current risk is low

        return render_template(
            "result.html",
            clev_pred=clev_pred,
            clev_proba=clev_proba,
            status=status,
            next_step=next_step,
            clev_roc=url_for('static', filename='images/cleveland_roc.png'),
            clev_cm=url_for('static', filename='images/cleveland_confusion.png'),
            logged_in=True
        )

    return render_template("cleveland_form.html", clev_features=clev_features, logged_in=True)

# ------------------ Step 2: Framingham Form ------------------
@app.route("/framingham", methods=["GET", "POST"])
def framingham_input():
    if not session.get("logged_in"):
        return redirect(url_for("login"))

    fram_features = fram_pipeline["features"]

    if request.method == "POST":
        fram_data = {f: request.form.get(f, 0.0) for f in fram_features}
        fram_pred, fram_proba = run_pipeline_predict(fram_pipeline, fram_data)

        return render_template(
            "future_result.html",
            fram_pred=fram_pred,
            fram_proba=fram_proba,
            fram_roc=url_for('static', filename='images/framingham_roc.png'),
            fram_cm=url_for('static', filename='images/framingham_confusion.png'),
            logged_in=True
        )

    return render_template("framingham_form.html", fram_features=fram_features, logged_in=True)

# ------------------ Run App ------------------
if __name__ == "__main__":
    app.run(debug=True)
