from transformers import AutoTokenizer, AutoModelForCausalLM
from functools import lru_cache


class conv_model:
    def __init__(self):
        self.model, self.tokenizer = self.get_conv_model()

    @staticmethod
    @lru_cache(maxsize=1)
    def get_conv_model():

        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct")
        model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct")

        return model, tokenizer

    def reformulate(self, question: str):
        prompt = [
            {
                "role": "system",
                "content": (
                    "You are a question rewriting assistant.\n"
                    "Your task is to rewrite the user's question so that it is clear, "
                    "complete and grammatically correct.\n\n"
                    "Rules:\n"
                    "1. Fix all spelling and grammar mistakes.\n"
                    "2. If the question is vague or too short, make it explicit "
                    "(for example, add the missing words).\n"
                    "3. If the question is already clear and correct, return it unchanged.\n"
                    "4. Keep the original meaning. Do not add information, do not answer the question.\n"
                    "5. Keep the same language as the user's question.\n"
                    "6. Output only the rewritten question, with no explanation and no quotes.\n\n"
                    "Examples:\n"
                    "Input: CNN ?\n"
                    "Output: What is a CNN?\n"
                    "Input: how work gradient descent\n"
                    "Output: How does gradient descent work?\n"
                    "Input: Quelle est la capitale de la France ?\n"
                    "Output: Quelle est la capitale de la France ?\n"
                ),
            },
            {"role": "user", "content": f"{question}"},
        ]

        if self.tokenizer.chat_template is None:
            self.tokenizer.chat_template = (
                "{% for message in messages %}"
                "{% if message['role'] == 'user' %}{{ 'User: ' + message['content'] + '\n' }}"
                "{% elif message['role'] == 'assistant' %}{{ 'Assistant: ' + message['content'] + '\n' }}"
                "{% endif %}"
                "{% endfor %}"
                "{% if add_generation_prompt %}{{ 'Assistant:' }}{% endif %}"
            )
        inputs = self.tokenizer.apply_chat_template(
            prompt,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        phrase = self.tokenizer.decode(
            outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        return phrase


@lru_cache(maxsize=1)
def get_ref():
    model = conv_model()
    return model


if __name__ == "__main__":
    gen = conv_model()
    question = "Who is Abraham Lincoln?"
    phrase = gen.reformulate(question=question)
