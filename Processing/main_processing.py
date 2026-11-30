import pandas as pd
import lancedb as ld
from chunker import chunk_cut
from tqdm import tqdm
from encoder import encode
import torch
import warnings
import pyarrow as pa
from lancedb.index import FTS

uri = "miniwikipedia"
db = ld.connect(uri)
data_path = r"dataset\passages.csv"
device = "cuda" if torch.cuda.is_available() else "cpu"

if device == "cpu":
    warnings.warn("No GPU finded this process may take a long time")


chunks = chunk_cut(path_to_full_dataset=data_path, columns=["passage"])
data_embed = []
data = []
k = 0
for i in tqdm(range(len(chunks))):
    id = chunks[i][0]
    chunk = chunks[i][1]
    chunk_embed = encode(chunk)
    for j in range(len(chunk_embed)):
        data_embed.append(
            {"chunk_id": k, "id": id, "chunk": chunk[j], "chunk_emb": chunk_embed[j]}
        )
        data.append([k, id, chunk[j]])

        k += 1
dim = 1024
schema = pa.schema(
    [
        pa.field("chunk_id", pa.int64()),
        pa.field("id", pa.string()),
        pa.field("chunk", pa.string()),
        pa.field("chunk_emb", pa.list_(pa.float32(), dim)),
    ]
)
table = db.create_table("docs", data=data_embed, schema=schema, mode="overwrite")
table.create_index("chunk", replace=True, config=FTS())
df = pd.DataFrame(data=data, columns=["chunk_id", "id", "chunk"])
df.to_csv("chunk.csv")
