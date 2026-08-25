from pathlib import Path
import json
import random
import re

import pandas as pd


INPUT_FILE = Path(
    "data/real_world/ichangemycity_complaints_2019_2022.csv"
)

OUTPUT_FILE = Path(
    "data/evaluation/civicintel_real_world_benchmark_v2.json"
)

RANDOM_SEED = 42

POSITIVE_PAIRS = 500
HARD_NEGATIVE_PAIRS = 500
CROSS_CATEGORY_PAIRS = 250


MIN_TEXT_LENGTH = 40
MIN_WORDS = 8


def clean_text(text: str) -> str:
    """Normalize civic complaint text."""

    text = str(text)

    text = text.replace("\n", " ")
    text = text.replace("\r", " ")
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def is_quality_text(text: str) -> bool:
    """Reject extremely short or low-information complaints."""

    if not text:
        return False

    if len(text) < MIN_TEXT_LENGTH:
        return False

    words = text.split()

    if len(words) < MIN_WORDS:
        return False

    # Reject text containing almost no alphabetic content.
    alphabetic = sum(char.isalpha() for char in text)

    if alphabetic < 20:
        return False

    return True


def load_data() -> pd.DataFrame:

    df = pd.read_csv(
        INPUT_FILE,
        encoding="cp1252",
    )

    required_columns = [
        "title",
        "description",
        "category_title",
        "sub_category_title",
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    # Remove exact duplicate records.
    df = df.drop_duplicates().copy()

    # Construct complaint text.
    df["title"] = df["title"].fillna("").astype(str)
    df["description"] = df["description"].fillna("").astype(str)

    df["text"] = (
        df["title"].map(clean_text)
        + ". "
        + df["description"].map(clean_text)
    ).map(clean_text)

    # Remove low-information complaints.
    df = df[
        df["text"].map(is_quality_text)
    ].copy()

    # Remove exact duplicate texts.
    df = df.drop_duplicates(
        subset=["text"]
    ).copy()

    df = df.reset_index(drop=True)

    return df


def text_signature(text: str) -> set[str]:
    """Create a simple word signature for duplicate protection."""

    words = re.findall(
        r"[a-zA-Z]+",
        text.lower(),
    )

    return set(words)


def jaccard_similarity(
    a: str,
    b: str,
) -> float:

    set_a = text_signature(a)
    set_b = text_signature(b)

    if not set_a or not set_b:
        return 0.0

    intersection = len(
        set_a.intersection(set_b)
    )

    union = len(
        set_a.union(set_b)
    )

    if union == 0:
        return 0.0

    return intersection / union


def are_near_duplicates(
    a: str,
    b: str,
) -> bool:

    # Very high word overlap usually means
    # the complaints are essentially duplicates.
    return jaccard_similarity(a, b) >= 0.85


def build_positive_candidates(
    df: pd.DataFrame,
) -> list[tuple]:

    candidates = []

    groups = df.groupby(
        "sub_category_title"
    )

    for subcategory, group in groups:

        if len(group) < 2:
            continue

        records = group.to_dict("records")

        # Shuffle locally later using global RNG.
        for i in range(len(records)):

            for j in range(
                i + 1,
                len(records),
            ):

                a = records[i]
                b = records[j]

                if are_near_duplicates(
                    a["text"],
                    b["text"],
                ):
                    continue

                candidates.append(
                    (
                        a,
                        b,
                        subcategory,
                    )
                )

    return candidates


def build_positive_pairs(
    df: pd.DataFrame,
    rng: random.Random,
) -> list[dict]:

    candidates = build_positive_candidates(df)

    rng.shuffle(candidates)

    selected = []

    # Track how many examples each subcategory contributes.
    subcategory_counts = {}

    for a, b, subcategory in candidates:

        current = subcategory_counts.get(
            subcategory,
            0,
        )

        # Prevent one huge subcategory from dominating.
        if current >= 25:
            continue

        selected.append(
            {
                "a": a["text"],
                "b": b["text"],
                "expected_similar": True,
                "category": a["category_title"],
                "subcategory": subcategory,
                "source": "real_world_positive_v2",
            }
        )

        subcategory_counts[subcategory] = (
            current + 1
        )

        if len(selected) >= POSITIVE_PAIRS:
            break

    return selected


def build_hard_negative_candidates(
    df: pd.DataFrame,
) -> list[tuple]:

    candidates = []

    groups = df.groupby(
        "category_title"
    )

    for category, group in groups:

        subgroups = {
            name: subgroup
            for name, subgroup in group.groupby(
                "sub_category_title"
            )
        }

        subcategories = list(
            subgroups.keys()
        )

        if len(subcategories) < 2:
            continue

        for i in range(
            len(subcategories)
        ):

            for j in range(
                i + 1,
                len(subcategories),
            ):

                sub_a = subcategories[i]
                sub_b = subcategories[j]

                rows_a = subgroups[sub_a]
                rows_b = subgroups[sub_b]

                # Limit candidate explosion.
                sample_a = rows_a.sample(
                    n=min(len(rows_a), 20),
                    random_state=RANDOM_SEED,
                )

                sample_b = rows_b.sample(
                    n=min(len(rows_b), 20),
                    random_state=RANDOM_SEED,
                )

                for _, row_a in sample_a.iterrows():

                    for _, row_b in sample_b.iterrows():

                        if are_near_duplicates(
                            row_a["text"],
                            row_b["text"],
                        ):
                            continue

                        candidates.append(
                            (
                                row_a,
                                row_b,
                                category,
                                sub_a,
                                sub_b,
                            )
                        )

    return candidates


def build_hard_negative_pairs(
    df: pd.DataFrame,
    rng: random.Random,
) -> list[dict]:

    candidates = build_hard_negative_candidates(
        df
    )

    rng.shuffle(candidates)

    selected = []

    for (
        row_a,
        row_b,
        category,
        sub_a,
        sub_b,
    ) in candidates:

        selected.append(
            {
                "a": row_a["text"],
                "b": row_b["text"],
                "expected_similar": False,
                "category": category,
                "subcategory_a": sub_a,
                "subcategory_b": sub_b,
                "source": "real_world_hard_negative_v2",
            }
        )

        if len(selected) >= HARD_NEGATIVE_PAIRS:
            break

    return selected


def build_cross_category_pairs(
    df: pd.DataFrame,
    rng: random.Random,
) -> list[dict]:

    groups = {
        category: group
        for category, group in df.groupby(
            "category_title"
        )
    }

    categories = list(
        groups.keys()
    )

    if len(categories) < 2:
        return []

    selected = []

    attempts = 0

    max_attempts = (
        CROSS_CATEGORY_PAIRS * 20
    )

    while (
        len(selected) < CROSS_CATEGORY_PAIRS
        and attempts < max_attempts
    ):

        attempts += 1

        category_a, category_b = rng.sample(
            categories,
            2,
        )

        row_a = groups[
            category_a
        ].sample(
            n=1,
            random_state=rng.randint(
                0,
                1_000_000,
            ),
        ).iloc[0]

        row_b = groups[
            category_b
        ].sample(
            n=1,
            random_state=rng.randint(
                0,
                1_000_000,
            ),
        ).iloc[0]

        if are_near_duplicates(
            row_a["text"],
            row_b["text"],
        ):
            continue

        selected.append(
            {
                "a": row_a["text"],
                "b": row_b["text"],
                "expected_similar": False,
                "category_a": category_a,
                "category_b": category_b,
                "source": "real_world_cross_category_v2",
            }
        )

    return selected


def print_statistics(
    df: pd.DataFrame,
    positive_pairs: list[dict],
    hard_negative_pairs: list[dict],
    cross_category_pairs: list[dict],
):

    print("\n" + "=" * 70)
    print("BENCHMARK QUALITY STATISTICS")
    print("=" * 70)

    print(
        f"Usable complaints        : {len(df)}"
    )

    print(
        f"Positive pairs           : {len(positive_pairs)}"
    )

    print(
        f"Hard-negative pairs      : {len(hard_negative_pairs)}"
    )

    print(
        f"Cross-category negatives : {len(cross_category_pairs)}"
    )

    print(
        f"Total benchmark pairs    : "
        f"{len(positive_pairs) + len(hard_negative_pairs) + len(cross_category_pairs)}"
    )

    print("\nTop source categories:")

    print(
        df["category_title"]
        .value_counts()
        .head(15)
        .to_string()
    )

    print("\nTop subcategories:")

    print(
        df["sub_category_title"]
        .value_counts()
        .head(15)
        .to_string()
    )


def main():

    print("=" * 70)
    print("CIVICINTEL REAL-WORLD BENCHMARK BUILDER v2")
    print("=" * 70)

    rng = random.Random(
        RANDOM_SEED
    )

    print("\nLoading dataset...")

    df = load_data()

    print(
        f"Usable high-quality complaints: {len(df)}"
    )

    print(
        "\nBuilding high-quality positive pairs..."
    )

    positive_pairs = build_positive_pairs(
        df,
        rng,
    )

    print(
        f"Positive pairs: {len(positive_pairs)}"
    )

    print(
        "\nBuilding hard-negative pairs..."
    )

    hard_negative_pairs = (
        build_hard_negative_pairs(
            df,
            rng,
        )
    )

    print(
        f"Hard-negative pairs: "
        f"{len(hard_negative_pairs)}"
    )

    print(
        "\nBuilding cross-category negatives..."
    )

    cross_category_pairs = (
        build_cross_category_pairs(
            df,
            rng,
        )
    )

    print(
        f"Cross-category pairs: "
        f"{len(cross_category_pairs)}"
    )

    benchmark = (
        positive_pairs
        + hard_negative_pairs
        + cross_category_pairs
    )

    rng.shuffle(
        benchmark
    )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            benchmark,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print_statistics(
        df,
        positive_pairs,
        hard_negative_pairs,
        cross_category_pairs,
    )

    print("\n" + "=" * 70)
    print("BENCHMARK V2 CREATED")
    print("=" * 70)

    print(
        f"\nSaved to:\n{OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()