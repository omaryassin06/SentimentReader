# model.py
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "distilbert-base-uncased"

class SentimentReaderModel: 
    # Initializes the class with a pre-trained model and tokenizer
    def __init__(self, num_labels=2):
        # Load a pre-trained tokenizer from the specified model name
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        # Load a pre-trained sequence classification model from the specified model name
        # and configure it to classify text into the specified number of labels
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, 
                                                                        num_labels=num_labels)

    # Tokenizes input text examples using the loaded tokenizer
    def tokenize_function(self, examples, max_length=128):
        # Apply the tokenizer to the "sentence" field of the input examples
        # with padding to the maximum length, truncation enabled, and a maximum length
        return self.tokenizer(
            examples["sentence"],
            padding="max_length",
            truncation=True,
            max_length=max_length,
        )