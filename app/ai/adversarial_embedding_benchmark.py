from app.ai.embedding_engine import embed_texts
import numpy as np


# ============================================================
# CIVICINTEL ENGINE 1
# ADVERSARIAL SEMANTIC EMBEDDING BENCHMARK
# ============================================================

print("=" * 78)
print("CIVICINTEL — ENGINE 1 ADVERSARIAL EMBEDDING BENCHMARK")
print("=" * 78)

print("\nModel: Qwen/Qwen3-Embedding-0.6B")
print("Purpose: Test semantic understanding under difficult civic-language cases")


# ============================================================
# COSINE SIMILARITY
# ============================================================

def cosine_similarity(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)

    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return float(np.dot(a, b) / denominator)


# ============================================================
# ADVERSARIAL TEST CASES
#
# Each case contains:
#   query
#   positive examples = same underlying issue
#   hard negatives = related words but different issue
# ============================================================

TEST_CASES = [

    {
        "name": "HOUSEHOLD WATER SUPPLY",
        "query": "humare ghar mein pani nahi aa raha hai",

        "positive": [
            "There is no water coming to our houses.",
            "Households are not receiving piped water.",
            "The residential water supply has stopped.",
        ],

        "negative": [
            "Farmers do not have enough irrigation water.",
            "The village school has no functional toilets.",
            "The electricity supply is frequently interrupted.",
            "The village has poor mobile network connectivity.",
        ],
    },

    {
        "name": "AGRICULTURAL IRRIGATION",
        "query": "kheton ke liye paani nahi mil raha hai",

        "positive": [
            "Farmers do not have reliable irrigation water.",
            "Agricultural fields lack adequate irrigation facilities.",
            "There is insufficient water available for farming.",
        ],

        "negative": [
            "People do not receive drinking water at home.",
            "The village school has no toilets.",
            "There are frequent electricity failures.",
            "Patients cannot find doctors at the health centre.",
        ],
    },

    {
        "name": "HEALTHCARE STAFF",
        "query": "gaon ke hospital mein doctor hi nahi hai",

        "positive": [
            "There is no doctor available at the village health centre.",
            "The rural hospital is operating without medical doctors.",
            "Patients cannot access a doctor at the local health facility.",
        ],

        "negative": [
            "The village has no ambulance service.",
            "The government school has no teachers.",
            "There is no clean drinking water.",
            "The village road is damaged.",
        ],
    },

    {
        "name": "AMBULANCE ACCESS",
        "query": "emergency mein ambulance nahi milti hai",

        "positive": [
            "Patients cannot get an ambulance during emergencies.",
            "The village has poor emergency ambulance access.",
            "Ambulances are unavailable when patients need urgent transport.",
        ],

        "negative": [
            "There is no doctor at the health centre.",
            "The village has frequent electricity failures.",
            "The road becomes unusable during monsoon.",
            "There are not enough teachers in the school.",
        ],
    },

    {
        "name": "SCHOOL TOILETS",
        "query": "school mein toilet kaam nahi kar raha hai",

        "positive": [
            "The government school has no functional toilets.",
            "Students do not have access to usable school sanitation facilities.",
            "The school toilets are broken and cannot be used.",
        ],

        "negative": [
            "The school does not have enough teachers.",
            "Households do not receive drinking water.",
            "Farmers lack irrigation water.",
            "Street lights are not working.",
        ],
    },

    {
        "name": "SCHOOL TEACHERS",
        "query": "school mein teachers bahut kam hain",

        "positive": [
            "There are not enough teachers in the government school.",
            "The school has a shortage of teaching staff.",
            "Students are affected because the school lacks teachers.",
        ],

        "negative": [
            "The school has no functional toilets.",
            "The village has no doctor.",
            "There is no drinking water at home.",
            "The village has frequent power cuts.",
        ],
    },

    {
        "name": "ROAD MONSOON FLOODING",
        "query": "baarish ke time gaon ki sadak doob jaati hai",

        "positive": [
            "The village road becomes unusable during heavy rain.",
            "Monsoon flooding makes the rural road inaccessible.",
            "Heavy rainfall causes the village road to flood every year.",
        ],

        "negative": [
            "The village has no drinking water.",
            "Farmers lack irrigation facilities.",
            "The school has broken toilets.",
            "There are frequent electricity outages.",
        ],
    },

    {
        "name": "ELECTRICITY",
        "query": "hamare area mein roz light chali jaati hai",

        "positive": [
            "There are frequent electricity failures in the area.",
            "The village experiences daily power cuts.",
            "Electricity supply is unreliable in our locality.",
        ],

        "negative": [
            "Street lights are not working.",
            "There is no drinking water.",
            "The village road floods during monsoon.",
            "The school lacks teachers.",
        ],
    },

    {
        "name": "STREET LIGHTING",
        "query": "raat mein gali ki street lights nahi jalti",

        "positive": [
            "Street lights in the neighbourhood are not working.",
            "The roads remain dark because the street lights are broken.",
            "There is no functioning street lighting at night.",
        ],

        "negative": [
            "There are frequent power cuts throughout the village.",
            "Households do not receive drinking water.",
            "The school has no working toilets.",
            "Farmers lack irrigation water.",
        ],
    },

    {
        "name": "MOBILE CONNECTIVITY",
        "query": "gaon mein mobile network bahut weak hai",

        "positive": [
            "The village has poor mobile network connectivity.",
            "Residents have difficulty getting a reliable mobile signal.",
            "Mobile connectivity is weak in the rural area.",
        ],

        "negative": [
            "The village has frequent electricity failures.",
            "There is no doctor at the health centre.",
            "The roads flood during monsoon.",
            "There is no clean drinking water.",
        ],
    },

    {
        "name": "WATER CONTAMINATION",
        "query": "ghar ka paani ganda hai aur peene layak nahi hai",

        "positive": [
            "The household drinking water is contaminated.",
            "People cannot safely drink the water supplied to their homes.",
            "The local water supply is polluted and unsafe for drinking.",
        ],

        "negative": [
            "There is no water supply to households.",
            "Farmers do not have irrigation water.",
            "The school toilets are broken.",
            "The village has frequent power cuts.",
        ],
    },

    {
        "name": "DRAINAGE",
        "query": "baarish ka paani gali mein jama ho jaata hai",

        "positive": [
            "Rainwater accumulates on the streets because drainage is inadequate.",
            "The neighbourhood experiences waterlogging after rainfall.",
            "Poor drainage causes rainwater to collect on the roads.",
        ],

        "negative": [
            "The household water supply has stopped.",
            "Farmers lack irrigation water.",
            "The village road is flooded because a river overflowed.",
            "The school has no functional toilets.",
        ],
    },

    {
        "name": "WASTE MANAGEMENT",
        "query": "hamare area mein kachra regularly collect nahi hota",

        "positive": [
            "Garbage is not collected regularly in the neighbourhood.",
            "Waste collection services are unreliable in the area.",
            "Household waste remains uncollected for several days.",
        ],

        "negative": [
            "The village has no drinking water.",
            "The school toilets are broken.",
            "There are frequent electricity outages.",
            "The village has poor mobile connectivity.",
        ],
    },

    {
        "name": "PUBLIC TRANSPORT",
        "query": "gaon se city jaane ke liye bus nahi milti",

        "positive": [
            "There is inadequate bus service connecting the village to the city.",
            "Residents have difficulty finding public buses to nearby towns.",
            "Public transport connectivity from the village is poor.",
        ],

        "negative": [
            "The village road becomes flooded during monsoon.",
            "There is no ambulance service.",
            "Mobile network connectivity is weak.",
            "Farmers lack irrigation water.",
        ],
    },

    {
        "name": "UNRELATED CIVIC ISSUE",
        "query": "hamare gaon mein bahut saare ped kaat diye gaye hain",

        "positive": [
            "Large-scale tree cutting is taking place in the village.",
            "The village is experiencing loss of trees and vegetation.",
            "Many trees have been removed from the local area.",
        ],

        "negative": [
            "There is no drinking water at home.",
            "The village hospital has no doctor.",
            "The school has insufficient teachers.",
            "There are frequent electricity failures.",
        ],
    },
]


# ============================================================
# PREPARE ALL TEXTS
# ============================================================

all_texts = []

for case in TEST_CASES:
    all_texts.append(case["query"])
    all_texts.extend(case["positive"])
    all_texts.extend(case["negative"])


print("\nTotal test cases:", len(TEST_CASES))
print("Total texts:", len(all_texts))

print("\nGenerating embeddings...")
embeddings = embed_texts(all_texts)

print("Embedding generation complete.")


# ============================================================
# PROCESS CASES
# ============================================================

index = 0

case_results = []

for case in TEST_CASES:

    query_embedding = embeddings[index]
    index += 1

    positive_embeddings = []

    for _ in case["positive"]:
        positive_embeddings.append(embeddings[index])
        index += 1

    negative_embeddings = []

    for _ in case["negative"]:
        negative_embeddings.append(embeddings[index])
        index += 1

    positive_scores = [
        cosine_similarity(query_embedding, emb)
        for emb in positive_embeddings
    ]

    negative_scores = [
        cosine_similarity(query_embedding, emb)
        for emb in negative_embeddings
    ]

    avg_positive = float(np.mean(positive_scores))
    avg_negative = float(np.mean(negative_scores))

    best_positive = max(positive_scores)
    best_negative = max(negative_scores)

    # Ranking test:
    # Every positive example should ideally rank above
    # every negative example.

    ranking_correct = best_positive > best_negative

    margin = best_positive - best_negative

    case_results.append({
        "name": case["name"],
        "avg_positive": avg_positive,
        "avg_negative": avg_negative,
        "best_positive": best_positive,
        "best_negative": best_negative,
        "margin": margin,
        "ranking_correct": ranking_correct,
    })

    print("\n" + "-" * 78)
    print(case["name"])
    print("-" * 78)

    print("Query:")
    print(" ", case["query"])

    print("\nPositive similarities:")

    for text, score in zip(case["positive"], positive_scores):
        print(f"  {score:.4f} | {text}")

    print("\nHard-negative similarities:")

    for text, score in zip(case["negative"], negative_scores):
        print(f"  {score:.4f} | {text}")

    print("\nCase summary:")
    print(f"  Average positive : {avg_positive:.4f}")
    print(f"  Average negative : {avg_negative:.4f}")
    print(f"  Best positive    : {best_positive:.4f}")
    print(f"  Best negative    : {best_negative:.4f}")
    print(f"  Separation margin: {margin:.4f}")

    if ranking_correct:
        print("  RESULT            : PASS")
    else:
        print("  RESULT            : FAIL")


# ============================================================
# OVERALL RESULTS
# ============================================================

total_cases = len(case_results)

passed_cases = sum(
    1 for result in case_results
    if result["ranking_correct"]
)

failed_cases = total_cases - passed_cases

pass_rate = passed_cases / total_cases * 100


print("\n")
print("=" * 78)
print("OVERALL ADVERSARIAL BENCHMARK RESULTS")
print("=" * 78)

print(f"\nTotal cases : {total_cases}")
print(f"Passed      : {passed_cases}")
print(f"Failed      : {failed_cases}")
print(f"Pass rate   : {pass_rate:.2f}%")


# ============================================================
# FAILURE ANALYSIS
# ============================================================

print("\n" + "=" * 78)
print("FAILURE ANALYSIS")
print("=" * 78)

failures = [
    result
    for result in case_results
    if not result["ranking_correct"]
]

if not failures:

    print("\nNo ranking failures detected.")

else:

    for result in failures:

        print("\nFAIL:")
        print(f"  Case             : {result['name']}")
        print(f"  Best positive    : {result['best_positive']:.4f}")
        print(f"  Best negative    : {result['best_negative']:.4f}")
        print(f"  Separation margin: {result['margin']:.4f}")


# ============================================================
# FINAL VERDICT
# ============================================================

print("\n" + "=" * 78)
print("ENGINE 1 VERDICT")
print("=" * 78)

if pass_rate >= 90:
    verdict = "STRONG"

elif pass_rate >= 75:
    verdict = "PROMISING — NEEDS HARD-CASE IMPROVEMENT"

elif pass_rate >= 60:
    verdict = "WEAK — REQUIRES IMPROVEMENT"

else:
    verdict = "FAIL — NOT READY"

print(f"\nVerdict: {verdict}")

print("\nIMPORTANT:")
print("This benchmark evaluates semantic ranking, not merely")
print("whether embeddings can be generated successfully.")

print("\n" + "=" * 78)
print("BENCHMARK COMPLETE")
print("=" * 78)