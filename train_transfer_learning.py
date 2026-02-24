import os
import torch
from datasets import load_dataset, Audio
from transformers import WhisperForConditionalGeneration, WhisperProcessor, Seq2SeqTrainer, Seq2SeqTrainingArguments
from peft import PeftModel, PeftConfig
from dataclasses import dataclass
from typing import Any, Dict, List, Union

# ==========================================
#  SETTINGS
# ==========================================
# 1. Input: Your previous best model (The one with 40% WER)
BASE_MODEL_CHECKPOINT = "./checkpoint-start"

# 2. Input: The new Augmented Data you just created
NEW_DATA_FOLDER = "./AUGMENTED_DATASET" 

# 3. Output: Where to save the final "Universal" model
OUTPUT_DIR = "./whisper-lora-universal"
# ==========================================

@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any
    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        # Split inputs and labels
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")

        # Mask padding with -100 so the model ignores it
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)
        
        # Remove beginning of sentence token if present
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]

        batch["labels"] = labels
        return batch

def main():
    print(f"🔄 Loading Base Model from {BASE_MODEL_CHECKPOINT}...")
    
    # 1. Load the Adapter Configuration
    peft_config = PeftConfig.from_pretrained(BASE_MODEL_CHECKPOINT)
    
    # 2. Load the Processor (Tokenizer + Feature Extractor)
    processor = WhisperProcessor.from_pretrained(peft_config.base_model_name_or_path)

    # 3. Load the Model
    # First, load the base OpenAI Whisper model
    base_model = WhisperForConditionalGeneration.from_pretrained(peft_config.base_model_name_or_path)
    # Then, attach your trained adapters (LoRA)
    model = PeftModel.from_pretrained(base_model, BASE_MODEL_CHECKPOINT)
    
    # Unfreeze the adapters so we can keep training them
    for name, param in model.named_parameters():
        if "lora" in name:
            param.requires_grad = True
            
    print("✅ Model Loaded. Trainable Parameters:")
    model.print_trainable_parameters()

    # 4. Load the Augmented Dataset
    print(f"\n📂 Loading Augmented Data from {NEW_DATA_FOLDER}...")
    # 'force_redownload' is CRITICAL here to ignore the old broken cache
    dataset = load_dataset("audiofolder", data_dir=NEW_DATA_FOLDER, split="train", download_mode="force_redownload")
    
    # Ensure audio is 16kHz (Whisper requirement)
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))

    # 5. Prepare Data (Tokenization)
    def prepare_dataset(batch):
        audio = batch["audio"]
        batch["input_features"] = processor.feature_extractor(audio["array"], sampling_rate=audio["sampling_rate"]).input_features[0]
        batch["labels"] = processor.tokenizer(batch["text"]).input_ids
        return batch

    print("⚙️  Processing dataset...")
    # Map the function over the dataset
    tokenized_dataset = dataset.map(prepare_dataset, remove_columns=dataset.column_names)

    # 6. Training Arguments
    training_args = Seq2SeqTrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=4,
        learning_rate=1e-5,
        warmup_steps=50,
        max_steps=200,
        fp16=True,
        logging_steps=10,
        save_steps=100,
        eval_strategy="no",           # Corrected argument name
        remove_unused_columns=False,
        report_to=["tensorboard"],
    )

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

    # 7. Initialize Trainer
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
        processing_class=processor.feature_extractor,  # Corrected argument name (was 'tokenizer')
    )

    # 8. Start Training
    print("\n🚀 Starting Transfer Learning (Bonus Round)...")
    trainer.train()

    # 9. Save Final Model
    print(f"\n💾 Saving Universal Model to {OUTPUT_DIR}...")
    trainer.save_model(OUTPUT_DIR)
    processor.save_pretrained(OUTPUT_DIR)
    print("✅ DONE! You have successfully completed Transfer Learning.")

if __name__ == "__main__":
    main()