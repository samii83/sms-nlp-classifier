from dataclasses import dataclass
from transformers import AutoTokenizer, AutoModelForSequenceClassification


@dataclass
class BertHelper:
    model_name: str = None
    num_labels: int = 2

    def get_tokenizer(self):
        return AutoTokenizer.from_pretrained(self.model_name)

    def get_model(self):
        return AutoModelForSequenceClassification.from_pretrained(self.model_name, num_labels=self.num_labels)
