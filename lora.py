import os
import pandas as pd
from sklearn.model_selection import train_test_split
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import torch
from sklearn.metrics import f1_score, accuracy_score
from sklearn.linear_model import LogisticRegression
# from gensim.models.doc2vec import Doc2Vec, TaggedDocument
import nltk
nltk.download('stopwords')
nltk.download('wordnet')
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import re
import numpy as np
from adapters import AutoAdapterModel, LoRAConfig
from time import time

def run_on_labels(labels):
    # Task 1
    train_df = pd.read_csv("train.csv")
    test_df = pd.read_csv("test.csv")
    lemma = WordNetLemmatizer()
    stop = stopwords.words('english')
    stop = [lemma.lemmatize(re.sub(r"[^a-z ]", "", x)) for x in stop]
    def preprocess(text):
        text = text.lower()
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[^a-z ]", "", text).split()
        text = [lemma.lemmatize(x) for x in text]
        text = [x for x in text if x not in stop]
        #text = [x for x in text if len(x) > 2]
        return text

    train_df["text_processed"] = train_df["text"].apply(preprocess)
    test_df["text_processed"] = test_df["text"].apply(preprocess)
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        train_df['text'], train_df[labels], test_size=0.1, random_state=42
    )
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    def preprocess_function(texts):
        return tokenizer(texts, padding=True, truncation=True, max_length=128)

    train_encodings = preprocess_function(list(train_texts))
    val_encodings = preprocess_function(list(val_texts))
    test_encodings = preprocess_function(list(test_df['text']))
    train_dataset = Dataset.from_dict({**train_encodings, "labels": train_labels.tolist()})
    val_dataset = Dataset.from_dict({**val_encodings, "labels": val_labels.tolist()})
    test_dataset = Dataset.from_dict({**test_encodings, "labels": test_df[labels].tolist()})

    # Task 2
    # start = time()
    # corpus = [TaggedDocument(doc, [i]) for i, doc in enumerate(train_df["text_processed"].tolist())]
    # doc2vec_model = Doc2Vec(
    #     corpus,
    #     vector_size=300,
    #     window=5,
    #     min_count=2,
    #     workers=4,
    # )
    # def get_vectors(doc2vec_model, tagged_docs):
    #     return np.array([doc2vec_model.infer_vector(doc) for doc in tagged_docs])

    # X_train = get_vectors(doc2vec_model, train_df["text_processed"])
    # y_train = train_df[labels].tolist()
    # X_test = get_vectors(doc2vec_model, test_df["text_processed"])
    # y_test = test_df[labels].tolist()
    # clf = LogisticRegression(max_iter=1000, random_state=42)
    # clf.fit(X_train, y_train)
    # y_pred = clf.predict(X_test)
    # print("Macro F1 for Doc2Vec:", f1_score(y_test, y_pred, average="macro"), "Time: ", time() - start)

    # Task 3
    start = time()
    model = AutoAdapterModel.from_pretrained("bert-base-uncased")
    config = LoRAConfig(r=12, alpha=12)
    model.add_adapter("trec", config=config)
    model.train_adapter("trec")
    model.add_classification_head("trec", num_labels=len(set(train_df[labels])))
    model.set_active_adapters("trec")
    training_args = TrainingArguments(
        learning_rate=1e-4,
        num_train_epochs=2,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=64,
        logging_steps=10,
        output_dir="./training_output",
        overwrite_output_dir=True,
        remove_unused_columns=False,
    )
    def compute_metrics(eval_pred):
        logits, labels_eval = eval_pred
        predictions = torch.argmax(torch.tensor(logits), dim=1)
        return {"F1 Macro": f1_score(labels_eval, predictions, average="macro")}
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics
    )
    trainer.train()
    test_results = trainer.predict(test_dataset)
    logits = test_results.predictions[1]
    labels_test = test_df[labels].tolist()
    predictions = torch.argmax(torch.tensor(logits), dim=1)
    print(f"F1 Macro score for adapter: {f1_score(labels_test, predictions, average='macro')}", "Time: ", time() - start)

    # Task 4
    start = time()
    num_labels = len(set(train_df[labels]))
    model = AutoModelForSequenceClassification.from_pretrained("bert-base-uncased", num_labels=num_labels)
    training_args = TrainingArguments(
        learning_rate=1e-4,
        num_train_epochs=1,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=64,
        logging_steps=10,
        output_dir="./training_output",
        overwrite_output_dir=True,
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics
    )
    trainer.train()
    test_results = trainer.predict(test_dataset)
    logits = test_results.predictions
    labels_test = test_df[labels].tolist()
    predictions = torch.argmax(torch.tensor(logits), dim=1)
    print(f"F1 Macro score for fine-tuning: {f1_score(labels_test, predictions, average='macro')}", "Time: ", time() - start)


run_on_labels("label-coarse")
# Macro F1 for Doc2Vec: 0.176, Training Time: 7sec
# Macro F1 for Adapters: 0.849, Training Time: 1307sec
# Macro F1: for Fine-Tuning: 0.942 Time:  1164sec
run_on_labels("label-fine")
# Macro F1 for Doc2Vec: 0.006 Time:  7sec
# F1 Macro score for adapter: 0.237 Time:  1279sec
# F1 Macro score for fine-tuning: 0.533 Time:  1128sec

# While adapters train faster per epoch, they don't perfectly adapt for
# complicated tasks with little training. For less complicated tasks, such as
# a binary classification, an adapter would scale to almost match the
# performance of fine-tuning with a lower run time and a much smaller file to
# be saved though.