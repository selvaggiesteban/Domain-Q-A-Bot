# Fine-tuning script for Domain QA Bot
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset
from trl import SFTTrainer
import torch

def fine_tune_domain_model():
    """Fine-tune DistilBERT for domain Q&A classification"""
    model_name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, 
        num_labels=2,
        device_map="auto"
    )
    
    # LoRA config - using v0.19 patterns with target_modules="all-linear"
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules="all-linear",  # PEFT v0.19: apply to all linear layers
        lora_dropout=0.05,
        bias="none",
        task_type="SEQ_CLS"
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # Load domain Q&A dataset
    dataset = load_dataset("json", data_files="domain_qa_pairs.jsonl", split="train")
    
    def format_prompt(example):
        return f"Question: {example['question']}\nAnswer: {example['answer']}"
    
    dataset = dataset.map(lambda x: {"text": format_prompt(x)})
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir="./domain-finetuned",
        num_train_epochs=5,
        per_device_train_batch_size=16,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=10,
        save_steps=100,
        optim="adamw_torch",
        warmup_steps=100,
        weight_decay=0.01
    )
    
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=training_args,
        dataset_text_field="text",
        max_seq_length=512,
        tokenizer=tokenizer
    )
    
    trainer.train()
    model.save_pretrained("./domain-finetuned")
    tokenizer.save_pretrained("./domain-finetuned")
    print("Fine-tuning complete! Model saved to ./domain-finetuned")

if __name__ == "__main__":
    fine_tune_domain_model()