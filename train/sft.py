import json
import torch
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader

def encode(sample,tok):
        prompt = tok.apply_chat_template(
        sample["messages"],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=sample["enable_thinking"],
    )
        completion = sample["completion"] + "<|im_end|>"
        
        prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        completion_ids = tok(completion, add_special_tokens=False)["input_ids"]
        input_ids=prompt_ids+completion_ids
        labels = [-100] * len(prompt_ids) + completion_ids #只学习回答部分
        attention_mask=[1] * len(input_ids)
        
        return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }

def check_mask(labels,completions,tok):
    answer_ids=[]
    for token_ids in labels:
        if token_ids != -100:
            answer_ids.append(token_ids)
    text=tok.decode(answer_ids)
    return text == completions + "<|im_end|>"

def collate(batch, tok):
    max_len=max(len(sample["input_ids"]) for sample in batch)
    
    all_input_ids = []
    all_attention_mask = []
    all_labels = []
    for sample in batch:
        pad_len = max_len - len(sample["input_ids"])
        padded_ids = sample["input_ids"]+[tok.pad_token_id] * pad_len
        padded_mask = sample["attention_mask"] + [0] * pad_len
        padded_labels = sample["labels"] + [-100] * pad_len
        
        all_input_ids.append(padded_ids)
        all_attention_mask.append(padded_mask)
        all_labels.append(padded_labels)
    
    return {
        "input_ids": torch.tensor(all_input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(all_attention_mask, dtype=torch.long),
        "labels": torch.tensor(all_labels, dtype=torch.long),
    }
    
def build_model(model_path):
    model = AutoModelForCausalLM.from_pretrained(model_path)
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    return model

def build_loader(encoded_samples, tok, batch_size):
    loader = DataLoader(
        encoded_samples,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate(batch, tok),
    )
    return loader

def train(model, loader, device,lr,epochs,grad_accum_steps):
    model = model.to(device)
    model.train()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.config.use_cache = False
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=lr,
    )
    
    for epoch in range(epochs):
        optimizer.zero_grad()
        for step,batch in enumerate(loader, start=1):
            batch = {
                key: value.to(device)
                for key, value in batch.items()
            }
            outputs = model(**batch)
            loss = outputs.loss
            loss.backward()
            if step%grad_accum_steps ==0 or step ==len(loader):
                optimizer.step()
                optimizer.zero_grad()
                
    

def parse_arg():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum_steps", type=int, default=8)
    return parser.parse_args()
    

def main():
    args = parse_arg()
    tok=AutoTokenizer.from_pretrained(args.model_path)
    
    samples=[]
    with open(args.data_path) as f:
        for line in f:
            sample = json.loads(line)
            samples.append(sample)
    
    encoded_samples = []
    for sample in samples:
        encoded_samples.append(encode(sample, tok))
    
    for sample, encoded in zip(samples, encoded_samples):
        assert check_mask(encoded["labels"], sample["completion"], tok), "训练目标检查失败"
        
    loader = build_loader(encoded_samples, tok, args.batch_size)
    model = build_model(args.model_path)
    train(model, loader, args.device, args.lr, args.epochs,args.grad_accum_steps)
    model.save_pretrained(args.output_dir)
    tok.save_pretrained(args.output_dir)

    
    
    
if __name__ == "__main__":
    main()
            
  