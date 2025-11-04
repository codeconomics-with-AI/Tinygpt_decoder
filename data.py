import torch
from torch.utils.data import Dataset, DataLoader
from typing import Optional
from datasets import load_dataset
from transformers import AutoTokenizer

# Define a custom PyTorch Dataset 
class TinyStoriesDataset(Dataset):
    # The constructor initializes the dataset object
    # dataset: the dataset loaded from Hugging Face
    # tokenizer: Hugging Face tokenizer
    # max_seq_len: maximum number of tokens per sample (model input length)
    def __init__(self, dataset, tokenizer, max_seq_len):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

    # Return a number of samples in dataset
    def __len__(self):
        return len(self.dataset)

    # Return one tokenized sample by index
    def __getitem__(self, idx):
        # Get the raw text from the dataset at position idx
        text = self.dataset[idx]['text']

        # Tokenizes the text into token indices
        # truncation = True: cuts off tokens longer than max_length
        # padding = 'max_length': pads shorter sequences to max_length with the PAD token
        # max_length = self.max_seq_len + 1: one extra token from the tokenizer so that inputs (all tokens except the last one ([:-1])) and 
        # labels (all tokens except the first one ([1:]), which are shifted for next-token prediction) end up exactly self.max_seq_len tokens long
        # return_tensors = 'pt': return PyTorch tensors instead of Python lists
        encoded = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_seq_len + 1,
            return_tensors='pt'
        )
        
        # Extract token IDs tensor
        # squeeze(0): remove extra batch dimension (result shape: [max_seq_len + 1])
        input_ids = encoded['input_ids'].squeeze(0)
        # Extract attention mask tensor, where 1 is real tokens and 0 is padding tokens. 
        # squeeze(0): remove extra batch dimension (result shape: [max_seq_len + 1])
        attention_mask = encoded['attention_mask'].squeeze(0)
        
        # Return dictionary:
        # 'input_ids': input tokens except the last one ([:-1])
        # 'labels': target tokens except the first one ([1:]), which are shifted for next-token prediction
        # 'attention_mask': mask excluding the last token, so it matches input_ids length
        return {
            'input_ids': input_ids[:-1],
            'labels': input_ids[1:],
            'attention_mask': attention_mask[:-1]
        }
    
# Collation function for DataLoader to combine individual sample tensors 'input_ids', 'labels', 'attention_mask' from a batch into a single 2D tensor 
# per field with shape: [batch_size, seq_len], what is required format for efficient batch processing by the model.
def collate_fn(batch):
    return {
        'input_ids': torch.stack([item['input_ids'] for item in batch]),
        'labels': torch.stack([item['labels'] for item in batch]),
        'attention_mask': torch.stack([item['attention_mask'] for item in batch])
    }

def build_tokenizer():
    """
    Function to build and configure a tokenizer for the model.

    Returns:
        Tokenizer with an added pad token if it is missing in the pretrained tokenizer 
    """
    # Load the pretrained tokenizer from Hugging Face
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    # Add a pad token if it is missing in the pretrained tokenizer
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': '<|pad|>'})
    return tokenizer

def build_dataloaders(tokenizer, max_seq_len=128, batch_size=4, num_workers=0):
    """
    Function to create training and validation DataLoaders for the dataset.

    Args:
        tokenizer: tokenizer used to convert text into input ids
        max_seq_len: maximum sequence length for tokenization
        batch_size: number of samples per batch
        num_workers: number of subprocesses for data loading

    Returns:
        train_loader: PyTorch DataLoader for training set
        val_loader: PyTorch DataLoader for validation set
    """
    # Load TinyStories dataset (train and validation splits) from Hugging Face Datasets
    dataset = load_dataset("roneneldan/TinyStories")
    # Wrap train split in a TinyStoriesDataset for tokenization and truncation
    train_dataset = TinyStoriesDataset(dataset['train'], tokenizer, max_seq_len)
    # Wrap validation split in a TinyStoriesDataset for tokenization and truncation
    val_dataset   = TinyStoriesDataset(dataset['validation'], tokenizer, max_seq_len)

    # Create DataLoader for the training dataset
    # shuffle=True: randomizes order of samples each epoch
    # collate_fn: combine individual sample tensors 'input_ids', 'labels', 'attention_mask' from a batch into a single 2D tensor 
    # per field with shape: [batch_size, seq_len]
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,num_workers=num_workers, collate_fn=collate_fn)
    # Create DataLoader for the validation dataset
    # shuffle=False: keeps validation data order fixed for consistent evaluation
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=collate_fn)
    return train_loader, val_loader