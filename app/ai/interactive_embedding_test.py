from app.ai.embedding_engine import embed_texts
import numpy as np


def cosine_similarity(a, b):
    a = np.asarray(a)
    b = np.asarray(b)

    return float(
        np.dot(a, b) /
        (np.linalg.norm(a) * np.linalg.norm(b))
    )


print("=" * 70)
print("CIVICINTEL — QWEN GENERAL INPUT EMBEDDING TEST")
print("=" * 70)

print("\nLoading Qwen embedding engine...")

# ---------------------------------------------------------
# ANY USER INPUT
# ---------------------------------------------------------

query = input("\nEnter any civic complaint/text: ").strip()

if not query:
    print("Error: input cannot be empty.")
    raise SystemExit(1)

# ---------------------------------------------------------
# REFERENCE CIVIC COMPLAINTS
# ---------------------------------------------------------

reference_texts = [
    "There is no doctor available at the village health centre.",
    "The village has no ambulance service and patients travel long distances.",
    "The government school has no functional toilets.",
    "The village road becomes unusable during the monsoon.",
    "Farmers do not have access to reliable irrigation water.",
    "Street lights in the village are not working.",
    "There is frequent electricity failure in the village.",
    "People do not have access to clean drinking water.",
    "The village has poor mobile network connectivity.",
    "There are not enough teachers in the government school.",
]

# ---------------------------------------------------------
# GENERATE EMBEDDINGS
# ---------------------------------------------------------

print("\nGenerating embeddings...")

all_texts = [query] + reference_texts

embeddings = embed_texts(all_texts)

query_embedding = embeddings[0]
reference_embeddings = embeddings[1:]

# ---------------------------------------------------------
# BASIC EMBEDDING INFORMATION
# ---------------------------------------------------------

print("\n" + "-" * 70)
print("EMBEDDING INFORMATION")
print("-" * 70)

print(f"Input text:")
print(f"  {query}")

print(f"\nEmbedding shape:")
print(f"  {query_embedding.shape}")

print(f"\nEmbedding dimension:")
print(f"  {len(query_embedding)}")

print(f"\nVector contains only finite values:")
print(f"  {np.isfinite(query_embedding).all()}")

print(f"\nVector norm:")
print(f"  {np.linalg.norm(query_embedding):.6f}")

# ---------------------------------------------------------
# SIMILARITY SEARCH
# ---------------------------------------------------------

results = []

for text, embedding in zip(reference_texts, reference_embeddings):
    similarity = cosine_similarity(query_embedding, embedding)

    results.append({
        "text": text,
        "similarity": similarity,
    })

results.sort(
    key=lambda x: x["similarity"],
    reverse=True
)

# ---------------------------------------------------------
# DISPLAY RESULTS
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("SEMANTIC SIMILARITY RESULTS")
print("=" * 70)

for i, result in enumerate(results, start=1):

    print(f"\n#{i}  Similarity: {result['similarity']:.4f}")
    print(f"    {result['text']}")

print("\n" + "=" * 70)
print("TEST COMPLETE")
print("=" * 70)