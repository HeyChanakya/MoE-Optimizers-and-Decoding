import os
from typing import Optional, List, Tuple
import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<vi>", "<ja>", "<en>"]
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
VI_ID = 3
JA_ID = 4
EN_ID = 5

def train_or_load_tokenizer(vocab_size: int = 32000, save_path: str = "tokenizer.json") -> Tokenizer:
    if os.path.exists(save_path):
        print(f"Loading existing tokenizer from {save_path}")
        return Tokenizer.from_file(save_path)
        
    print("Training new BPE tokenizer...")
    dataset = load_dataset("belumind/en-vi-ja-curated-500k-triplets", split="train")
    
    # Initialize tokenizer with BPE
    tokenizer = Tokenizer(models.BPE())
    # Standard pre-tokenization (splits on whitespace & punctuation, handles bytes)
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    
    # Iterator over the dataset to yield text for training
    def text_iterator():
        for i in range(0, len(dataset), 1000):
            batch = dataset[i:i+1000]
            for text in batch["en"]: yield text
            for text in batch["vi"]: yield text
            for text in batch["ja"]: yield text

    # Trainer
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
    )
    
    tokenizer.train_from_iterator(text_iterator(), trainer=trainer)
    tokenizer.save(save_path)
    print(f"Tokenizer trained and saved to {save_path}")
    return tokenizer

class TranslationDataset(Dataset):
    def __init__(self, hf_dataset, tokenizer: Tokenizer, max_length: int = 256):
        self.dataset = hf_dataset
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        # 2 samples per entry (vi->en and ja->en)
        return len(self.dataset) * 2

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        entry_idx = idx // 2
        is_ja = idx % 2 != 0
        
        entry = self.dataset[entry_idx]
        en_text = entry["en"]
        
        if is_ja:
            src_text = entry["ja"]
            src_token = "<ja>"
        else:
            src_text = entry["vi"]
            src_token = "<vi>"
            
        # Format: <bos> <src_lang> src_text <en> en_text <eos>
        src_encoded = self.tokenizer.encode(src_text).ids
        tgt_encoded = self.tokenizer.encode(en_text).ids
        
        # Build sequence
        src_lang_id = JA_ID if is_ja else VI_ID
        
        # <bos> <src_lang> src_text <en>
        prompt_ids = [BOS_ID, src_lang_id] + src_encoded + [EN_ID]
        # en_text <eos>
        completion_ids = tgt_encoded + [EOS_ID]
        
        input_ids = prompt_ids + completion_ids
        
        # Truncate if necessary
        if len(input_ids) > self.max_length:
            input_ids = input_ids[:self.max_length]
            prompt_len = min(len(prompt_ids), self.max_length)
        else:
            prompt_len = len(prompt_ids)
            
        # Labels: -100 for prompt, target IDs for completion
        labels = [-100] * prompt_len + input_ids[prompt_len:]
        
        # Pad if necessary (we'll also handle this in collate_fn to be dynamic, but good to have)
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)

def collate_fn(batch):
    input_ids = [item[0] for item in batch]
    labels = [item[1] for item in batch]
    
    # Pad input_ids with PAD_ID
    input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=PAD_ID)
    # Pad labels with -100
    labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)
    
    return input_ids, labels

def get_dataloaders(tokenizer_path: str = "tokenizer.json", batch_size: int = 32, max_length: int = 256):
    tokenizer = train_or_load_tokenizer(save_path=tokenizer_path)
    
    # Load dataset
    dataset = load_dataset("belumind/en-vi-ja-curated-500k-triplets", split="train")
    
    # Split train/val (e.g., 99% train, 1% val)
    split = dataset.train_test_split(test_size=0.01, seed=42)
    train_ds = split["train"]
    val_ds = split["test"]
    
    train_dataset = TranslationDataset(train_ds, tokenizer, max_length)
    val_dataset = TranslationDataset(val_ds, tokenizer, max_length)
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, 
        collate_fn=collate_fn, num_workers=4, pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, 
        collate_fn=collate_fn, num_workers=4, pin_memory=True
    )
    
    return train_loader, val_loader, tokenizer
