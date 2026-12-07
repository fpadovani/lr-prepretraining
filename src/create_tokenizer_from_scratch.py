from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

# Define the full vocabulary
special_tokens = ["[PAD]", "[UNK]", "[BOS]", "[EOS]"]
bracket_tokens = [f"ĠBRACKET_{i}" for i in range(128)]

vocab = {tok: i for i, tok in enumerate(special_tokens + bracket_tokens)}
# vocab size = 4 + 128 = 132

# Build the tokenizer
tokenizer_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
tokenizer_backend.pre_tokenizer = Whitespace()

tokenizer = PreTrainedTokenizerFast(
    tokenizer_object=tokenizer_backend,
    unk_token="[UNK]",
    pad_token="[PAD]",
    bos_token="[BOS]",
    eos_token="[EOS]",
)

# Test it
print(tokenizer.encode("ĠBRACKET_0 ĠBRACKET_5 ĠBRACKET_127"))
# Should give [4, 9, 131]

print(f"Vocab size: {len(tokenizer)}")  # 132

# Save locally and push to hub
tokenizer.push_to_hub("fpadovani/shuff-dyck-unique-tokenizer")
