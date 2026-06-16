"""Scrape Mayo Clinic disease pages into the JSON corpus used by the RAG system.

Each page is reduced to a list of ``{"section": ..., "content": [...]}`` objects, which is
exactly the shape ``rag.load_all_json`` expects. Output is written to ``data/disease_data/``.
"""

import json
import os
import time

import requests
from bs4 import BeautifulSoup

from clinical_rag import DATA_DIR

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    )
}

# 25 diseases: (name, Mayo Clinic symptoms-causes page URL).
DISEASE_PAGES = [
    ("Alzheimer's Disease", "https://www.mayoclinic.org/diseases-conditions/alzheimers-disease/symptoms-causes/syc-20350447"),
    ("Tuberculosis", "https://www.mayoclinic.org/diseases-conditions/tuberculosis/symptoms-causes/syc-20351250"),
    ("Diabetes", "https://www.mayoclinic.org/diseases-conditions/diabetes/symptoms-causes/syc-20371444"),
    ("Hypertension", "https://www.mayoclinic.org/diseases-conditions/high-blood-pressure/symptoms-causes/syc-20373410"),
    ("Asthma", "https://www.mayoclinic.org/diseases-conditions/asthma/symptoms-causes/syc-20369653"),
    ("Parkinson's Disease", "https://www.mayoclinic.org/diseases-conditions/parkinsons-disease/symptoms-causes/syc-20376055"),
    ("Hepatitis B", "https://www.mayoclinic.org/diseases-conditions/hepatitis-b/symptoms-causes/syc-20366802"),
    ("Hepatitis C", "https://www.mayoclinic.org/diseases-conditions/hepatitis-c/symptoms-causes/syc-20354278"),
    ("Lung Cancer", "https://www.mayoclinic.org/diseases-conditions/lung-cancer/symptoms-causes/syc-20374620"),
    ("Breast Cancer", "https://www.mayoclinic.org/diseases-conditions/breast-cancer/symptoms-causes/syc-20352470"),
    ("Prostate Cancer", "https://www.mayoclinic.org/diseases-conditions/prostate-cancer/symptoms-causes/syc-20353087"),
    ("Colorectal Cancer", "https://www.mayoclinic.org/diseases-conditions/colon-cancer/symptoms-causes/syc-20353669"),
    ("Cirrhosis", "https://www.mayoclinic.org/diseases-conditions/cirrhosis/symptoms-causes/syc-20351487"),
    ("Osteoporosis", "https://www.mayoclinic.org/diseases-conditions/osteoporosis/symptoms-causes/syc-20351968"),
    ("Arthritis", "https://www.mayoclinic.org/diseases-conditions/arthritis/symptoms-causes/syc-20350772"),
    ("COPD", "https://www.mayoclinic.org/diseases-conditions/copd/symptoms-causes/syc-20353679"),
    ("Stroke", "https://www.mayoclinic.org/diseases-conditions/stroke/symptoms-causes/syc-20350113"),
    ("Depression", "https://www.mayoclinic.org/diseases-conditions/depression/symptoms-causes/syc-20356007"),
    ("Anxiety Disorder", "https://www.mayoclinic.org/diseases-conditions/anxiety/symptoms-causes/syc-20350961"),
    ("Migraine", "https://www.mayoclinic.org/diseases-conditions/migraine-headache/symptoms-causes/syc-20360201"),
    ("Epilepsy", "https://www.mayoclinic.org/diseases-conditions/epilepsy/symptoms-causes/syc-20350093"),
    ("Pneumonia", "https://www.mayoclinic.org/diseases-conditions/pneumonia/symptoms-causes/syc-20354204"),
    ("Kidney Failure", "https://www.mayoclinic.org/diseases-conditions/kidney-failure/symptoms-causes/syc-20369048"),
    ("Gastritis", "https://www.mayoclinic.org/diseases-conditions/gastritis/symptoms-causes/syc-20355807"),
    ("Peptic Ulcer", "https://www.mayoclinic.org/diseases-conditions/peptic-ulcer/symptoms-causes/syc-20354223"),
]

# Headings / boilerplate text to drop (navigation, footer, marketing).
SKIP_KEYWORDS = [
    "Mayo Clinic", "Newsletter", "Donate", "Contact", "Privacy",
    "Cookies", "Terms", "Follow us", "Download", "Book", "Store",
]


def fetch_page(url: str) -> str:
    resp = requests.get(url, headers=HEADERS, timeout=15)
    resp.raise_for_status()
    return resp.text


def _is_boilerplate(text: str) -> bool:
    return any(keyword in text for keyword in SKIP_KEYWORDS)


def parse_mayo_clinic_page(html_text: str):
    """Extract sections from a Mayo Clinic page, keyed off ``h2`` (falling back to ``h3``)."""
    soup = BeautifulSoup(html_text, "html.parser")
    results = []

    for heading in soup.find_all("h2"):
        section_name = heading.get_text(strip=True)
        if not section_name or len(section_name) < 3 or _is_boilerplate(section_name):
            continue

        content_parts = []
        current = heading.find_next_sibling()
        while current and current.name not in ["h1", "h2"]:
            if current.name == "p":
                text = current.get_text(strip=True)
                if text and len(text) > 20 and not _is_boilerplate(text):
                    content_parts.append(text)
            elif current.name in ["ul", "ol"]:
                for li in current.find_all("li", recursive=False):
                    text = li.get_text(strip=True)
                    if text and len(text) > 10 and not _is_boilerplate(text):
                        content_parts.append(text)
            elif current.name == "div":
                for p in current.find_all("p", recursive=True):
                    text = p.get_text(strip=True)
                    if text and len(text) > 20 and not _is_boilerplate(text):
                        content_parts.append(text)
                for li in current.find_all("li", recursive=True):
                    text = li.get_text(strip=True)
                    if text and len(text) > 10 and not _is_boilerplate(text):
                        content_parts.append(text)
            current = current.find_next_sibling()

        if content_parts:
            # Deduplicate while preserving order.
            results.append({"section": section_name, "content": list(dict.fromkeys(content_parts))})

    if not results:  # Fallback for pages that use h3 as the top heading level.
        for heading in soup.find_all("h3"):
            section_name = heading.get_text(strip=True)
            if not section_name or len(section_name) < 3 or _is_boilerplate(section_name):
                continue
            content_parts = []
            current = heading.find_next_sibling()
            while current and current.name not in ["h1", "h2", "h3"]:
                if current.name == "p":
                    text = current.get_text(strip=True)
                    if text and len(text) > 20:
                        content_parts.append(text)
                current = current.find_next_sibling()
            if content_parts:
                results.append({"section": section_name, "content": list(dict.fromkeys(content_parts))})

    return results


def save_to_json(disease_name: str, data, output_dir=DATA_DIR):
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{disease_name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    total_items = sum(len(section.get("content", [])) for section in data)
    print(f"Saved: {path} ({len(data)} sections, {total_items} content items)")


def main():
    print("Scraping Mayo Clinic disease pages...")
    success_count = 0
    for disease_name, url in DISEASE_PAGES:
        print(f"\nScraping: {disease_name}")
        try:
            data = parse_mayo_clinic_page(fetch_page(url))
            if data and any(section.get("content") for section in data):
                save_to_json(disease_name, data)
                success_count += 1
            else:
                print(f"  No content found for {disease_name}")
                save_to_json(disease_name, [])
            time.sleep(2)  # Be polite: rate-limit requests.
        except Exception as e:
            print(f"  Error scraping {disease_name}: {e}")
            save_to_json(disease_name, [])

    print(f"\nScraping complete: {success_count}/{len(DISEASE_PAGES)} pages with content.")


if __name__ == "__main__":
    main()
