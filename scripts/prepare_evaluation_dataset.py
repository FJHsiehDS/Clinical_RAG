"""Build the evaluation dataset by sampling MedQuAD questions into the project's categories.

Maps MedQuAD ``focus_area`` values onto the 7 disease categories the RAG system covers,
samples a fixed number per category as in-scope ("relevant") questions, and adds a set of
clearly out-of-scope ("unrelated") questions to test the abstention mechanism.

Requires ``data/medquad.csv`` (large; not committed -- see the README for the download link).
Writes ``data/evaluation_dataset.csv``.
"""

import numpy as np
import pandas as pd

from clinical_rag import EVAL_DATASET, MEDQUAD_CSV

# MedQuAD focus_area -> our 7 disease categories.
CATEGORY_MAPPING = {
    "Cardiovascular": [
        "Heart Failure", "Heart Attack", "High Blood Pressure", "Stroke",
        "Peripheral Arterial Disease (P.A.D.)", "High Blood Cholesterol",
        "Diabetes, Heart Disease, and Stroke", "Atherosclerosis",
        "Coronary Artery Disease", "Hypertension", "Atrial Fibrillation",
        "Cardiomyopathy", "Deep Vein Thrombosis", "Pulmonary Embolism",
    ],
    "Neurological": [
        "Alzheimer's Disease", "Parkinson's Disease", "Stroke", "Epilepsy",
        "Multiple Sclerosis", "Dementia", "Migraine", "Balance Problems",
        "Huntington's Disease", "Meningitis", "Encephalitis",
        "Amyotrophic Lateral Sclerosis", "Neuropathy", "Peripheral Neuropathy",
    ],
    "Gastrointestinal": [
        "Colorectal Cancer", "Crohn Disease", "Celiac Disease", "Cirrhosis",
        "GERD", "Gastroesophageal Reflux", "Ulcerative Colitis",
        "Irritable Bowel Syndrome", "Hepatitis", "Pancreatitis",
        "Diverticulitis", "Hemorrhoids", "Gallstones",
        "Short Bowel Syndrome", "Cyclic Vomiting Syndrome",
    ],
    "Respiratory": [
        "COPD", "Lung Cancer", "Asthma", "Pneumonia", "Bronchitis",
        "Emphysema", "Tuberculosis", "Pulmonary Fibrosis",
        "Sleep Apnea", "Cystic Fibrosis",
    ],
    "Endocrine/Metabolic": [
        "Diabetes", "Causes of Diabetes", "Hypoglycemia", "Thyroid Disease",
        "Osteoporosis", "Obesity", "Metabolic Syndrome",
        "Hypothyroidism", "Hyperthyroidism", "Graves' Disease",
        "Hashimoto's Thyroiditis", "Addison's Disease", "Cushing's Syndrome",
        "Hemochromatosis", "Wilson Disease",
    ],
    "Musculoskeletal": [
        "Rheumatoid Arthritis", "Osteoarthritis", "Gout", "Osteoporosis",
        "Fibromyalgia", "Lupus", "Psoriatic Arthritis", "Ankylosing Spondylitis",
        "Bursitis", "Tendinitis", "Carpal Tunnel Syndrome",
    ],
    "Kidney/Renal": [
        "Kidney Disease", "Urinary Tract Infections in Children",
        "Kidney Dysplasia", "Chronic Kidney Disease", "Kidney Stones",
        "Polycystic Kidney Disease", "Bladder Cancer", "Kidney Cancer",
        "Urinary Tract Infection",
    ],
}

# Topics deliberately outside the 7 categories, used as out-of-scope test cases.
UNRELATED_TOPICS = [
    "Breast Cancer", "Prostate Cancer", "Skin Cancer", "Leukemia",
    "Endometrial Cancer", "Neuroblastoma", "Pituitary Tumors",
    "Prescription and Illicit Drug Abuse", "Anxiety Disorders",
    "Medicare and Continuing Care", "Surviving Cancer",
    "Shingles", "Psoriasis", "Narcolepsy", "Dry Mouth", "Dry Eye",
    "Problems with Taste", "Problems with Smell", "Cataract",
    "Age-related Macular Degeneration", "Glaucoma", "Diabetic Retinopathy",
    "Gum (Periodontal) Disease",
]

# Per-category sample counts (4 x 29 + 3 x 28 = 200 in-scope samples).
SAMPLES_PER_CATEGORY = {
    "Cardiovascular": 29, "Neurological": 29, "Gastrointestinal": 29,
    "Respiratory": 29, "Endocrine/Metabolic": 28, "Musculoskeletal": 28,
    "Kidney/Renal": 28,
}


def prepare_evaluation_dataset(input_csv=MEDQUAD_CSV, output_csv=EVAL_DATASET,
                               relevant_per_category=29, unrelated_count=20, random_seed=42):
    """Sample MedQuAD into a labelled evaluation dataset and write it to ``output_csv``."""
    print(f"Loading {input_csv}...")
    df = pd.read_csv(input_csv)
    print(f"Total rows in MedQuAD: {len(df)}")

    df = df.dropna(subset=["focus_area"])
    df = df[df["focus_area"].str.strip() != ""]
    print(f"Rows with valid focus_area: {len(df)}")

    np.random.seed(random_seed)
    evaluation_data = []

    for category, topics in CATEGORY_MAPPING.items():
        category_df = df[df["focus_area"].isin(topics)]
        if len(category_df) == 0:
            print(f"Warning: no data found for {category}")
            continue
        target = SAMPLES_PER_CATEGORY.get(category, relevant_per_category)
        sampled = category_df.sample(n=min(target, len(category_df)), random_state=random_seed).copy()
        sampled["category"] = category
        sampled["is_relevant"] = True
        evaluation_data.append(sampled)
        print(f"{category}: sampled {len(sampled)} rows")

    unrelated_df = df[df["focus_area"].isin(UNRELATED_TOPICS)]
    if len(unrelated_df) >= unrelated_count:
        unrelated_sampled = unrelated_df.sample(n=unrelated_count, random_state=random_seed).copy()
    else:
        print(f"Warning: only {len(unrelated_df)} unrelated rows available")
        unrelated_sampled = unrelated_df.copy()
    unrelated_sampled["category"] = "Unrelated"
    unrelated_sampled["is_relevant"] = False
    evaluation_data.append(unrelated_sampled)
    print(f"Unrelated: sampled {len(unrelated_sampled)} rows")

    final_dataset = pd.concat(evaluation_data, ignore_index=True)
    final_dataset = final_dataset.sample(frac=1, random_state=random_seed).reset_index(drop=True)
    final_dataset = final_dataset[["question", "answer", "source", "focus_area", "category", "is_relevant"]]
    final_dataset.to_csv(output_csv, index=False)

    print("\n" + "=" * 80)
    print("EVALUATION DATASET SUMMARY")
    print("=" * 80)
    print(f"Total samples: {len(final_dataset)}")
    print("\nBreakdown by category:")
    print(final_dataset["category"].value_counts().to_string())
    print(f"\nRelevant: {final_dataset['is_relevant'].sum()}  "
          f"Unrelated: {(~final_dataset['is_relevant']).sum()}")
    print(f"\nDataset saved to: {output_csv}")
    return final_dataset


if __name__ == "__main__":
    prepare_evaluation_dataset()
    print("\nEvaluation dataset preparation complete.")
