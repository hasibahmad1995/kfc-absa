"""The clarity classifier: is a question clear, or vague (and, in one version, clear but not present in the reviews)?

The author's design (2026-12-23): notebook 13 showed that a line on the search score cannot tell a vague question from a clear one
("Is this place good?" scored 0.41, above clear questions), so a trained classifier does it. The author chose to compare a linear
model with two tree-based ones (all scikit-learn) and keep the best one by measurement, and to train both a 2-group version
(clear / vague) and a 3-group version (clear / not present / vague) and keep the better one.

Input for each question: its BGE-M3 vector (1,024 numbers, the same model as the search) plus 4 numbers about what the search found
(search_signals(): the step-1 numbers of notebook 13). The vector carries the wording; the search numbers carry what the reviews hold,
which the wording alone cannot show.

Model choice (compare()): each model's settings are tuned by 5-fold cross-validation on the training half only, scored by macro F1
(the mean of the F1 of each group, so a small group counts as much as a large one). Then each model is scored once on the held-out half. The model kept is the one with the best cross-validated score; the held-out
score reports how well it does on new questions and is not used to pick (picking by it would make it look better than it is).
"""
import numpy as np

KINDS_2 = ("clear", "vague")
SIGNALS = ("best score", "mean of top 5", "topics in top 10", "agreement in top 10")


def search_signals(found, matrix, row_of, topics_of):
    """The 4 numbers about what the search found (notebook 13, step 1). found: [(opinion id, reranker score)], best first.
    matrix: the opinion vectors (one row each, normalised); row_of: {opinion id: row}; topics_of: {opinion id: set of topics}."""
    if not found:
        return dict.fromkeys(SIGNALS, 0.0)
    ids = [int(i) for i, _ in found]
    scores = np.array([s for _, s in found], dtype=float)
    top10 = ids[:10]
    vecs = matrix[[row_of[i] for i in top10]]
    pairs = (vecs @ vecs.T)[np.triu_indices(len(top10), k=1)]
    return {"best score": float(scores[0]), "mean of top 5": float(scores[:5].mean()),
            "topics in top 10": float(len(set().union(*(topics_of.get(i, set()) for i in top10)))),
            "agreement in top 10": float(pairs.mean()) if len(pairs) else 0.0}


def features(vectors, signals):
    """One row per question: its vector, then its 4 search numbers (in SIGNALS order). signals: [dict from search_signals()]."""
    extra = np.array([[s[name] for name in SIGNALS] for s in signals], dtype=float)
    return np.hstack([np.asarray(vectors, dtype=float), extra])


def models(seed=0):
    """{name: (model, settings to try)}. The settings grids are small on purpose: a few hundred questions."""
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return {
        "logistic regression": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, class_weight="balanced")),
                                {"logisticregression__C": [0.001, 0.01, 0.1, 1.0]}),
        "random forest": (RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=seed, n_jobs=-1),
                          {"max_features": ["sqrt", 0.1], "min_samples_leaf": [1, 3]}),
        "gradient boosting": (HistGradientBoostingClassifier(class_weight="balanced", random_state=seed),
                              {"learning_rate": [0.05, 0.1], "max_depth": [3, None]}),
    }


def split(kinds, seed=0, test_share=0.5):
    """(train rows, test rows): a split that keeps each kind's share the same in both halves."""
    from sklearn.model_selection import train_test_split
    rows = np.arange(len(kinds))
    return train_test_split(rows, test_size=test_share, stratify=kinds, random_state=seed)


def compare(X_train, y_train, X_test, y_test, seed=0, folds=5):
    """(table, fitted): for each model, the settings picked by cross-validation on the training half, its cross-validated macro F1,
    and its macro F1, accuracy and recall of each group on the held-out half. fitted: {name: the model refitted on the whole training
    half with the picked settings}."""
    import pandas as pd
    from sklearn.metrics import accuracy_score, f1_score, recall_score
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    labels = sorted(set(y_train) | set(y_test))
    rows, fitted = [], {}
    for name, (model, grid) in models(seed).items():
        search = GridSearchCV(model, grid, scoring="f1_macro", cv=cv, n_jobs=1).fit(X_train, y_train)
        predicted = search.predict(X_test)
        recalls = recall_score(y_test, predicted, labels=labels, average=None, zero_division=0)
        rows.append({"model": name, "settings picked": search.best_params_, "macro F1 (cross-validation)": search.best_score_,
                     "macro F1 (held-out)": f1_score(y_test, predicted, average="macro"),
                     "accuracy (held-out)": accuracy_score(y_test, predicted),
                     **{f"found of {k} (held-out)": r for k, r in zip(labels, recalls)}})
        fitted[name] = search.best_estimator_
    return pd.DataFrame(rows), fitted


# SetFit with LoRA (notebook 13, section 14) ----------------------------------------------------------------------------
# The author's call (2026-12-24): train BGE-M3 itself on the labels, the SetFit way (Tunstall et al. 2022): pairs of questions,
# same label -> cosine 1, different labels -> cosine 0 (CosineSimilarityLoss, SetFit's default), then a classifier on the new
# vectors. BGE-M3 does not fit on the laptop's 8 GB graphics card for full training, so its own numbers stay frozen and only LoRA
# numbers are trained (Hu et al. 2021; the peft library). Settings: SetFit's defaults where they apply (batch 16, 1 round, 10% warm-up);
# the learning rate is higher than SetFit's 2e-5 because LoRA trains far fewer numbers (the LoRA paper also used higher rates); not tuned.
LORA = {"r": 8, "lora_alpha": 16, "lora_dropout": 0.1, "target_modules": ["query", "value"]}   # LoRA paper: query and value
PAIRS_PER_QUESTION = 20      # the SetFit paper's R: 20 same-label and 20 different-label pairs per question
TRAIN = {"learning_rate": 1e-4, "batch_size": 16, "epochs": 1, "warmup_ratio": 0.1, "max_seq_length": 64}


def contrastive_pairs(texts, labels, per_question=PAIRS_PER_QUESTION, seed=0):
    """[(text a, text b, target)]: for each question, `per_question` partners with the same label (target 1.0) and `per_question`
    with another label (target 0.0), drawn at random with replacement (as the SetFit paper does). A question is never paired with
    itself. Needs at least 2 questions in a label and 2 labels."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    by_label = {k: np.flatnonzero(labels == k) for k in np.unique(labels)}
    if len(by_label) < 2 or min(len(v) for v in by_label.values()) < 2:
        raise ValueError("need 2 labels with at least 2 questions each")
    pairs = []
    for i, k in enumerate(labels):
        same = by_label[k][by_label[k] != i]
        other = np.flatnonzero(labels != k)
        pairs += [(texts[i], texts[j], 1.0) for j in rng.choice(same, per_question)]
        pairs += [(texts[i], texts[j], 0.0) for j in rng.choice(other, per_question)]
    order = rng.permutation(len(pairs))
    return [pairs[n] for n in order]


def train_lora(pairs, out_dir, model_name="BAAI/bge-m3", seed=0, lora=LORA, train=TRAIN):
    """Train LoRA numbers on `pairs` (from contrastive_pairs()) and save only them to out_dir. Returns the training log (the loss
    every 50 steps, and the time). Needs a graphics card."""
    import time

    import torch
    from datasets import Dataset
    from peft import LoraConfig, TaskType
    from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments,
                                       losses)
    torch.manual_seed(seed)
    model = SentenceTransformer(model_name, device="cuda")
    model.max_seq_length = train["max_seq_length"]
    model.add_adapter(LoraConfig(task_type=TaskType.FEATURE_EXTRACTION, **lora))
    data = Dataset.from_dict({"sentence1": [a for a, _, _ in pairs], "sentence2": [b for _, b, _ in pairs],
                              "score": [float(s) for _, _, s in pairs]})
    args = SentenceTransformerTrainingArguments(
        output_dir=str(out_dir) + "_checkpoints", num_train_epochs=train["epochs"], per_device_train_batch_size=train["batch_size"],
        learning_rate=train["learning_rate"], warmup_ratio=train["warmup_ratio"], bf16=True, seed=seed, save_strategy="no",
        logging_steps=50, report_to="none", disable_tqdm=True)
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=data, loss=losses.CosineSimilarityLoss(model))
    start = time.time()
    trainer.train()
    model.save_pretrained(str(out_dir))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"minutes": round((time.time() - start) / 60, 1), "pairs": len(pairs), "trainable numbers": trainable,
            "all numbers": sum(p.numel() for p in model.parameters()),
            "loss": [(h["step"], h["loss"]) for h in trainer.state.log_history if "loss" in h]}


def load_lora(out_dir, device=None):
    """The model saved by train_lora(): BGE-M3 with its trained LoRA numbers."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(str(out_dir), device=device)


# An LLM as the clarity check (notebook 13, section 15) -------------------------------------------------------------------
# After three tries with small trained models (12-14 of the author's first 20), GLM is tested as the check. The definition is the
# author's (notebook 13, section 10), stated by meaning only: no word lists and no labelled question in the prompt (the author:
# "just don't overfit by giving fixed list of words"). The topics come from the database. The wording is Claude's.
JUDGE_SYSTEM = """You check a question that a company member asks about the customer reviews of their restaurants, before the
reviews are searched. Decide whether the question is clear or vague. There is no earlier chat.

- clear: the question points to something the reviews record: one of the topics below, a good or bad feeling, the star rating, or a
  time. Every word that matters can mean only one thing here. A word that points back is fine when only one thing here can be meant.
  A question is not vague because it is broad: the answer can sum up many reviews.
- vague: you cannot tell what it asks about, so the user has to be asked first. That is when nothing in it points to what the
  reviews record; or a word can mean more than one thing here, or has no settled meaning here; or it points to something the user
  never named.

The topics the reviews are filed under:
{topics}

Reply with JSON only: first "why" (one short sentence), then "label"."""


# Version 2 (2026-12-24): version 1 called 14 company-only questions vague ("customer reviews do not record this"), because
# "points to something the reviews record" read as "the reviews hold the answer". The author: whether the reviews hold something
# cannot be known before the search, and the search can say so later. So the check judges only whether you can tell what is asked.
JUDGE_SYSTEM_V2 = """You check a question that a company member asks about the customer reviews of their restaurants, before the
reviews are searched. Decide only whether you can tell what the question asks. There is no earlier chat.

Do not judge whether the reviews hold the answer. Nobody knows that before the search, and the search will say so if they do not.
A question about something the reviews may never mention is still clear when you can tell what it asks.

- clear: you can tell what it asks about, and every word that matters can mean only one thing here. A word that points back is fine
  when only one thing here can be meant. A question is not vague because it is broad: the answer can sum up many reviews. A
  question about what to improve or what to promote asks what the reviews complain about or praise most.
- vague: you cannot tell what it asks about, so the user has to be asked first. That is when it names nothing to look at; or a word
  can mean more than one thing here, or has no settled meaning here; or it points to something the user never named.

The topics the reviews are filed under, to help tell what a question is about (a question does not need to use these names):
{topics}

Reply with JSON only: first "why" (one short sentence), then "label"."""


def judge_system(topics, template=None):
    """The prompt with the topic list. topics: {topic: description}, read from the database. template: JUDGE_SYSTEM (default) or
    JUDGE_SYSTEM_V2."""
    return (template or JUDGE_SYSTEM).format(topics="\n".join(f"- {t}: {d}" for t, d in topics.items()))


def judge_schema():
    return {"name": "clarity", "strict": True,
            "schema": {"type": "object", "additionalProperties": False, "required": ["why", "label"],
                       "properties": {"why": {"type": "string", "description": "one short sentence"},
                                      "label": {"type": "string", "enum": list(KINDS_2)}}}}


def model_judge(model, system, log=None):
    """judge(question) -> "clear", "vague", or None when the reply cannot be read. log gets one entry per call (use, problems, why)."""
    from kfc_absa.ask_back import ask_structured

    def judge(question):
        reply, use, problems = ask_structured(model, system, question, judge_schema())
        label = reply.get("label") if isinstance(reply, dict) else None
        if log is not None:
            log.append({"use": use, "problems": problems, "why": (reply or {}).get("why") if isinstance(reply, dict) else None})
        return label if label in KINDS_2 else None
    return judge
