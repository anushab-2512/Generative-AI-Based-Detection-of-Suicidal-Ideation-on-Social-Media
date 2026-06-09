import requests
import csv
import time
import os
import ssl
import xml.etree.ElementTree as ET
from datetime import datetime

ssl._create_default_https_context = ssl._create_unverified_context

# ================= CONFIG =================
BASE_DIR = "/content/drive/MyDrive/PROJECT"
os.makedirs(BASE_DIR, exist_ok=True)

OUTPUT_CSV = os.path.join(BASE_DIR, "mental_health_highrisk_dataset.csv")

HEADERS = {
    "User-Agent": "Mozilla/5.0 (academic-research-project)"
}

# ================= UPDATED SUBREDDITS =================
SUBREDDITS = [
    "SuicideWatch",
    "SuicidalThoughts",
    "SuicideBereavement",
    "SelfHarmScars",
    "SelfHarmRecovery",
    "depression",
    "depressed",
    "depression_help",
    "mentalhealth",
    "mentalhealthsupport",
    "anxiety",
    "AnxietyDepression",
    "selfharm",
    "StopSelfHarm",
    "ForeverAlone",
    "ForeverSingle",
    "lonely",
    "Loneliness",
    "sad",
    "offmychest",
    "TrueOffMyChest",
    "MMFB",
    "KindVoice",
    "Needafriend",
    "socialanxiety",
    "Agoraphobia",
    "LifeSucks",
    "lost",
    "hardshipmates",
    "GriefSupport",
    "breakups",
    "heartbreak",
    "mentalillness",
    "BPD",
    "ptsd",
    "CPTSD",
    "traumatoolbox",
    "traumaticsurvivors",
    "emotionalabuse",
    "emotionalneglect",
    "raisedbynarcissists",
    "domesticviolence",
    "abusesurvivors"
]

seen_urls = set()

# ================= COUNT FUNCTION =================
def get_total_count():
    if not os.path.exists(OUTPUT_CSV):
        return 0
    with open(OUTPUT_CSV, "r", encoding="utf-8") as f:
        return sum(1 for _ in f) - 1  # minus header

# ================= CSV WRITE =================
def save_row(row):
    file_exists = os.path.exists(OUTPUT_CSV)
    with open(OUTPUT_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "subreddit",
                "title",
                "content",
                "url",
                "scraped_at"
            ])
        writer.writerow(row)

# ================= RSS SCRAPER =================
def scrape_rss(subreddit):
    rss_url = f"https://www.reddit.com/r/{subreddit}/.rss"
    new_count = 0

    try:
        res = requests.get(rss_url, headers=HEADERS, timeout=10)
        res.raise_for_status()
    except Exception as e:
        print(f"RSS error for r/{subreddit}:", e)
        return 0

    root = ET.fromstring(res.content)

    for entry in root.findall("{http://www.w3.org/2005/Atom}entry"):
        title = entry.find("{http://www.w3.org/2005/Atom}title").text
        link = entry.find("{http://www.w3.org/2005/Atom}link").attrib["href"]
        content_elem = entry.find("{http://www.w3.org/2005/Atom}content")
        content = content_elem.text if content_elem is not None else ""

        if link in seen_urls:
            continue

        seen_urls.add(link)

        save_row([
            subreddit,
            title.strip(),
            content.strip(),
            link,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ])

        new_count += 1
        print(f"NEW [{subreddit}] →", title[:70])
        time.sleep(2)

    return new_count

# ================= CONTINUOUS RUN =================
def run_continuously(interval=300):
    print("\n🔄 Live data collection started")
    print("Subreddits included:")
    for s in SUBREDDITS:
        print(" - r/" + s)

    total_before = get_total_count()
    print(f"\n📊 Records already collected: {total_before}\n")

    while True:
        cycle_new = 0

        for sub in SUBREDDITS:
            cycle_new += scrape_rss(sub)

        total_now = get_total_count()

        print("\n📈 Cycle summary:")
        print(f"   New records this cycle: {cycle_new}")
        print(f"   Total records collected: {total_now}")

        print(f"\n⏳ Sleeping {interval} seconds...\n")
        time.sleep(interval)

# ================= RUN =================
if __name__ == "__main__":
    run_continuously(interval=300)  # every 5 minutes
