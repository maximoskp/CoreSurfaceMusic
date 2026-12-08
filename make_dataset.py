from utils.dataUtils import make_splits_generator
from utils.tokenizer import make_tokenizer
from datasets import load_dataset

dataset_to_make = 'selection'
# dataset_to_make = 'pool'

print('loading lakh midicaps data')
dset = load_dataset("korigamik/lakh-midicaps-dedup", dataset_to_make, split="train")
print('ok')

print('making tokenizer')
tokenizer = make_tokenizer()
print('ok')

print(f'making {dataset_to_make} dataset')
make_splits_generator(dset, tokenizer, save_path=f'data/{dataset_to_make}')
print('ok')
