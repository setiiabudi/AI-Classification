"""Evaluate sealed SMS holdouts separately from translated email diagnostics."""

import json

from sklearn.metrics import confusion_matrix

from .bilingual_data import ROOT
from .bilingual_predict import load_models
from .bilingual_train import build_training_sets, split_record


OUTPUT_PATH = ROOT / "outputs" / "bilingual_report.json"


def binary_metrics(truth, predicted):
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(truth, predicted, labels=["ham", "spam"]).ravel())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "test_samples": len(truth), "spam_precision": precision, "spam_recall": recall,
        "spam_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "false_negative": fn, "false_positive": fp,
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def evaluate_all(save=True):
    models, manifest = load_models()
    sets = build_training_sets()
    if split_record(sets) != manifest.get("splits"):
        raise ValueError("Evaluation split differs from the saved model manifest")
    _, english_test = sets["english"]
    _, sms_test = sets["indonesian"]
    _, email_test = sets["email"]
    english_pred = models["english"].predict(english_test.text).tolist()
    sms_pred = models["indonesian_binary"].predict(sms_test.text).tolist()
    email_pred = models["indonesian_binary"].predict(email_test.text).tolist()

    categories = []
    detail_model = models["indonesian_detail"]
    for text, label in zip(sms_test.text, sms_pred):
        if label == "ham":
            categories.append("normal")
        else:
            probabilities = detail_model.predict_proba([text])[0]
            categories.append(str(detail_model.classes_[probabilities.argmax()])
                              if probabilities.max() >= manifest["detail_threshold"] else "unknown")
    category_names = ["normal", "promo", "penipuan", "unknown"]
    matrix = confusion_matrix(sms_test.label, categories, labels=category_names)
    report = {
        "model_sha256": manifest["models"], "dataset_sha256": manifest["sources"],
        "english_sms": binary_metrics(english_test.label.tolist(), english_pred),
        "indonesian_sms": {
            "binary": binary_metrics(sms_test.binary_label.tolist(), sms_pred),
            "category_labels": category_names,
            "category_confusion": matrix.tolist(),
            "recall_by_category": {category_names[i]: float(matrix[i, i] / matrix[i].sum())
                                   for i in range(3)},
        },
        "email_out_of_domain": binary_metrics(email_test.label.tolist(), email_pred),
        "email_used_in_binary_training": manifest["email_selection"]["used"],
    }
    if save:
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    results = evaluate_all()
    for key in ("english_sms", "indonesian_sms", "email_out_of_domain"):
        binary = results[key]["binary"] if key == "indonesian_sms" else results[key]
        print(f"{key}: recall={binary['spam_recall']:.3f} precision={binary['spam_precision']:.3f} "
              f"missed_spam={binary['false_negative']} false_alarms={binary['false_positive']}")
    print("Report:", OUTPUT_PATH)
