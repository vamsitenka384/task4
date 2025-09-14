# Install required libraries
!pip install torch transformers

# Import libraries
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch

# Load pre-trained GPT-2 model and tokenizer
tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
model = GPT2LMHeadModel.from_pretrained('gpt2')

# Text generation function
def generate_text(prompt, max_length=200, temperature=0.7, top_p=0.95):
    input_ids = tokenizer.encode(prompt, return_tensors='pt')
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_length=max_length,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    generated = tokenizer.decode(outputs, skip_special_tokens=True)
    return generated

# Example 1: Generate text about the Solar System
prompt = "Explain the structure of the Solar System:"
print(generate_text(prompt))
