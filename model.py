
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup
)
from peft import get_peft_model, LoraConfig, TaskType
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import torch.nn.functional as F
from tqdm.auto import tqdm
import shutil
import os
from accelerate import Accelerator

class Dataset(Dataset):
    def __init__(self, df, tokenizer, max_length=512):
        self.data = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data.loc[idx]
        text = item['text']
        label = int(item['label'])
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            truncation=True,
            padding='max_length',
            return_tensors="pt"
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def train(model, loader, optimizer, scheduler, accelerator, max_grad_norm=1.0):
    model.train()
    total_loss = 0
    all_preds, all_labels = [], []
    progress_bar = tqdm(loader, desc="Training", leave=False)

    for batch in progress_bar:
        optimizer.zero_grad()

        outputs = model(
            input_ids=batch['input_ids'],
            attention_mask=batch['attention_mask'],
            labels=batch['labels']
        )


        if torch.isnan(outputs.loss):
            print("NaN loss detected! Skipping batch.")
            continue

        loss = outputs.loss
        total_loss += loss.item()


        accelerator.backward(loss)


        if max_grad_norm > 0:
            accelerator.clip_grad_norm_(model.parameters(), max_grad_norm)

        optimizer.step()
        scheduler.step()


        if accelerator.is_main_process:
            with torch.no_grad():
                preds = torch.argmax(F.softmax(outputs.logits, dim=1), dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(batch['labels'].cpu().numpy())

        progress_bar.set_postfix(loss=f"{loss.item():.4f}")


    if accelerator.is_main_process:
        if len(all_preds) > 0:
            return total_loss/len(loader), accuracy_score(all_labels, all_preds)
        else:
            return float('nan'), 0.0
    return 0.0, 0.0

def evaluate(model, loader, accelerator):
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []
    progress_bar = tqdm(loader, desc="Validation", leave=False)

    with torch.no_grad():
        for batch in progress_bar:
            outputs = model(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
                labels=batch['labels']
            )


            if torch.isnan(outputs.loss):
                print("NaN loss detected in validation! Skipping batch.")
                continue

            total_loss += outputs.loss.item()

            if accelerator.is_main_process:
                preds = torch.argmax(F.softmax(outputs.logits, dim=1), dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(batch['labels'].cpu().numpy())

            progress_bar.set_postfix(loss=f"{outputs.loss.item():.4f}")

    if accelerator.is_main_process:
        if len(all_preds) > 0:
            return total_loss/len(loader), accuracy_score(all_labels, all_preds)
        else:
            return float('nan'), 0.0
    return 0.0, 0.0

def predict(model, loader, accelerator):
    model.eval()
    preds = []
    probs_1 = []
    bar = tqdm(loader, desc="Predicting", leave=False)

    with torch.no_grad():
        for batch in bar:
            outputs = model(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask']
            )

            if accelerator.is_main_process:
                probs = F.softmax(outputs.logits, dim=1)
                batch_preds = torch.argmax(probs, dim=1).cpu().numpy()
                preds.extend(batch_preds)
                probs_1.extend(probs[:, 1].cpu().numpy())

    if accelerator.is_main_process:
        return preds, probs_1
    return [], []

class TestDataset(Dataset):
    def __init__(self, df, tokenizer, max_length=512):
        self.data = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data.loc[idx]
        text = item['text']
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            truncation=True,
            padding='max_length',
            return_tensors="pt"
        )
        out = {
            'input_ids':      encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze()
        }
        return out

def main():

    accelerator = Accelerator(mixed_precision='fp16')

    train_csv      = "path/to/train.csv"  # train.csv 경로를 지정하세요
    model_name     = "Qwen/Qwen3-1.7B"
    batch_size     = 4
    learning_rate  = 5e-6
    num_epochs     = 5
    max_length     = 128
    seed           = 42
    max_grad_norm  = 1.0


    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if accelerator.is_main_process:
        print(f"Loading data from {train_csv}")

    df = pd.read_csv(train_csv)
    df = df.dropna(subset=['text'])
    df['text'] = df['text'].astype(str)


    if accelerator.is_main_process:
        print(f"Data shape: {df.shape}")
        print(f"Label distribution: {df['label'].value_counts()}")


    train_df, val_df = train_test_split(df, test_size=0.1, random_state=seed, stratify=df['label'])


    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    tokenizer.pad_token_id = tokenizer.eos_token_id


    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        torch_dtype=torch.float32,
        trust_remote_code=True
    )

    model.config.pad_token_id = model.config.eos_token_id


    peft_config = LoraConfig(
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "down_proj", "up_proj"],
        task_type=TaskType.SEQ_CLS,
        inference_mode=False,
        r=16,
        lora_alpha=32,
        lora_dropout=0.1
    )
    model = get_peft_model(model, peft_config)


    for name, param in model.named_parameters():
        if param.requires_grad:

            if torch.isnan(param).any():
                print(f"NaN weights found in {name}. Reinitializing...")
                if 'weight' in name:
                    nn.init.xavier_normal_(param.data)
                elif 'bias' in name:
                    nn.init.zeros_(param.data)


    train_dataset = Dataset(train_df, tokenizer, max_length=max_length)
    val_dataset   = Dataset(val_df, tokenizer, max_length=max_length)
    train_loader  = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader    = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)


    optimizer = AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=0.01,
        eps=1e-8,
        betas=(0.9, 0.999)
    )

    total_steps = len(train_loader) * num_epochs

    warmup_steps = int(total_steps * 0.1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )


    model, optimizer, train_loader, val_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, val_loader, scheduler
    )


    if accelerator.is_main_process:
        if not os.path.exists('checkpoint'):
            os.makedirs('checkpoint')

    best_acc = 0.0


    test_csv = "path/to/test.csv"  # test.csv 경로를 지정하세요
    test_df = pd.read_csv(test_csv)
    test_dataset = TestDataset(test_df, tokenizer, max_length=max_length)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)


    test_loader = accelerator.prepare(test_loader)


    patience = 3
    patience_counter = 0
    best_val_loss = float('inf')


    for epoch in range(num_epochs):
        if accelerator.is_main_process:
            print(f"Epoch {epoch+1}/{num_epochs}")

        train_loss, train_acc = train(model, train_loader, optimizer, scheduler, accelerator, max_grad_norm)
        val_loss, val_acc = evaluate(model, val_loader, accelerator)

        if accelerator.is_main_process:
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f}")
            print(f"Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc:.4f}")


            if not (torch.isnan(torch.tensor(val_loss)) or torch.isnan(torch.tensor(train_loss))):
                if val_acc > best_acc:
                    best_acc = val_acc
                    ckpt = f"checkpoint/epoch{epoch+1}_acc{val_acc:.4f}.pt"


                    unwrapped_model = accelerator.unwrap_model(model)


                    accelerator.save(unwrapped_model.state_dict(), ckpt)
                    shutil.copyfile(ckpt, 'checkpoint/best_model.pt')
                    print(f"Best model saved: {ckpt}")


                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        print(f"Early stopping triggered after {epoch+1} epochs")
                        break
            else:
                print("NaN values detected, skipping model saving for this epoch")

                for param_group in optimizer.param_groups:
                    param_group['lr'] = param_group['lr'] * 0.5
                print(f"Learning rate reduced to {optimizer.param_groups[0]['lr']}")


    accelerator.wait_for_everyone()


    if accelerator.is_main_process:

        best_model_path = 'checkpoint/best_model.pt'
        if os.path.exists(best_model_path):

            unwrapped_model = accelerator.unwrap_model(model)
            unwrapped_model.load_state_dict(torch.load(best_model_path))
            model = accelerator.prepare(unwrapped_model)


            pred_labels, pred_probs_1 = predict(model, test_loader, accelerator)

            ids = test_df['id'].tolist() if 'id' in test_df.columns else list(range(len(test_df)))
            sub_df = pd.DataFrame({'id': ids, 'label': pred_labels, 'prob_1': pred_probs_1})
            sub_path = "model_output.csv"
            sub_df.to_csv(sub_path, index=False)
            print(f"Submission saved to {sub_path}")
        else:
            print("No best model checkpoint found. Using the last model state for predictions.")

            pred_labels, pred_probs_1 = predict(model, test_loader, accelerator)

            ids = test_df['id'].tolist() if 'id' in test_df.columns else list(range(len(test_df)))
            sub_df = pd.DataFrame({'id': ids, 'label': pred_labels, 'prob_1': pred_probs_1})
            sub_path = "model_output.csv"
            sub_df.to_csv(sub_path, index=False)
            print(f"Submission saved to {sub_path}")

if __name__=="__main__":
    main()
