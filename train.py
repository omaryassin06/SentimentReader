import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from transformers import Trainer, TrainingArguments, DataCollatorWithPadding
from data import load_sst2
from model import SentimentReaderModel

def compute_metrics(eval_pred):
    logits = eval_pred.predictions if hasattr(eval_pred, "predictions") else eval_pred[0]
    labels = eval_pred.label_ids   if hasattr(eval_pred, "label_ids")   else eval_pred[1]

    preds = np.argmax(logits, axis=-1)

    return {
        "accuracy": accuracy_score(labels, preds),
        "f1_weighted": f1_score(labels, preds, average="weighted", zero_division=0),
        "f1_macro":    f1_score(labels, preds, average="macro",    zero_division=0),
    }

# Define the main function
def main():
    """
    Main function for training the model.
    """
    # Load the SST-2 dataset
    ds = load_sst2()

    # Initialize the SentimentReaderModel with 2 labels
    g = SentimentReaderModel(num_labels=2)
    
    # Tokenize the dataset using the model's tokenize function
    tokenized = ds.map(g.tokenize_function, batched=True)
    
    # Remove the "sentence" column and rename the "label" column to "labels"
    tokenized = tokenized.remove_columns(["sentence"]).rename_column("label", "labels")
    
    # Set the format of the dataset to "torch"
    tokenized.set_format("torch")
    
    # Define the data collator for padding
    data_collator = DataCollatorWithPadding(tokenizer=g.tokenizer)
    
    # Define the training arguments
    args = TrainingArguments(
        output_dir="./out",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=32,
        num_train_epochs=2,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
    )
    
    # Initialize the trainer with the model, args, and dataset
    trainer = Trainer(
        model=g.model,
        args=args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=g.tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )
    
    # Train the model
    trainer.train()
    
    # Evaluate the model on the test set
    trainer.evaluate(tokenized["test"])
    
    # Save the best model to the "./checkpoints/best" directory
    g.model.save_pretrained("./checkpoints/best")
    g.tokenizer.save_pretrained("./checkpoints/best")

# Run the main function if the script is executed directly
if __name__ == "__main__":
    main()