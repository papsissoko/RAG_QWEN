from LLM.llm_model import Qwen
from Retrieval.search import search
from Conversational_query.conv_model import conv_model
import warnings

model = Qwen()
ref_model = conv_model()
prompt = "How many long was Lincoln's formal education?"
prompt_ = ref_model.reformulate(prompt)
if prompt != prompt_:
    warnings.warn(" Your prompt has been reformulated by the LLM ")
chunks = search(prompt)

messages = model.generate(context=chunks, question=prompt_)
print(messages)
