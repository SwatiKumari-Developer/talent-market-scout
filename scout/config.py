import os
from dotenv import load_dotenv

load_dotenv()

MIN_POSTINGS = int(os.getenv("MIN_POSTINGS", "15"))  # relevant postings needed to skip broadening
MAX_RETRIES = 2            # spec: broaden at most twice
MAX_CLARIFY_ROUNDS = 2     # after this we stop asking and proceed with stated assumptions
BATCH_SIZE = 50            # postings per LLM analysis call (each batch is one parallel Send)
MAX_ANALYSE = 400          # hard cap on postings sent to the LLM (most recent first)
MAX_TOOL_CALLS = 6         # cap on search calls the model may issue per fetch round
TARGET_POSTINGS = 100

# Adzuna country code -> currency of its salary figures
COUNTRY_CURRENCY = {
    "us": "USD", "gb": "GBP", "in": "INR", "au": "AUD", "ca": "CAD", "de": "EUR",
    "fr": "EUR", "nl": "EUR", "it": "EUR", "es": "EUR", "at": "EUR", "be": "EUR",
    "pl": "PLN", "br": "BRL", "mx": "MXN", "nz": "NZD", "sg": "SGD", "za": "ZAR",
    "ch": "CHF",
}
