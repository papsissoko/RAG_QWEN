from transformers import AutoTokenizer, AutoModelForCausalLM
from functools import lru_cache


class Qwen:
    @staticmethod
    @lru_cache(maxsize=1)
    def get_model():
        model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B")
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
        return model, tokenizer

    def __init__(self):
        self.model, self.tokenizer = self.get_model()

    def generate(self, context: str, question: str):
        prompt = [
            {
                "role": "system",
                "content": (
                    "You are an assistant specialized in enterprise document analysis.\n"
                    "Answer the question based EXCLUSIVELY on the provided context passages.\n\n"
                    "CITING RULES:\n"
                    "1. Every factual statement or recommendation MUST end with a reference to its supporting passage (e.g., [Passage X] or [Passage 1, Passage 2]).\n"
                    "2. NEVER cite any passage when declaring that an answer is missing or not covered.\n\n"
                    "NEGATIVE CONSTRAINT:\n"
                    "Do not assume, invent, or extrapolate. If the context does not contain enough information to answer the question, output EXACTLY this response and nothing else:\n"
                    '"The requested information is not available in the provided documents."'
                ),
            },
            {
                "role": "user",
                "content": f"CONTENT:\n{context}\n\nQUESTION:\n{question}",
            },
        ]
        inputs = self.tokenizer.apply_chat_template(
            prompt,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=4096,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        phrase = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        phrase_ = phrase.split("</think>")[-1]

        return phrase_


@lru_cache(maxsize=1)
def get_qwen():
    return Qwen()
