
import torch 
import torch.nn
from  torch.utils.data import DataLoader, Dataset, random_split
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace
from pathlib import Path

def get_data_items(dataset, lang):
    for point in dataset:
        yield point['translation'][lang]
        
def get_or_build_tokenizer(config, dataset, lang):
    tokenizer_path = Path(config['tokenizer_file'].format(lang))
    if not Path.exists(tokenizer_path):
        tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        trainer = WordLevelTrainer(special_tokens=["[SOS]", "[EOS]", "[UNK]", "[PAD]"], min_frequency=2)
        tokenizer.train_from_iterator(get_data_items(dataset, lang), trainer=trainer)
        tokenizer.save(str(tokenizer_path))
        
        

    else:
        tokenizer = Tokenizer.from_file(str(tokenizer_path))

    return tokenizer


# DataSet Class
import torch
from torch.utils.data import Dataset
from typing import Any

class TranslationDataset(Dataset):
    def __init__(self, dataset, src_tokenizer, tgt_tokenizer, lang_tgt, seq_len)-> None:
        super().__init__()
        self.dataset = dataset
        self.src_sentences = [point['translation'][lang_tgt] for point in dataset]
        self.tgt_sentences = [point['translation'][lang_tgt] for point in dataset]
        self.src_tokenizer = src_tokenizer
        self.tgt_tokenizer = tgt_tokenizer
        self.max_seq_len = max_seq_len
