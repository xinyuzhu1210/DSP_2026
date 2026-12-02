from text_unidecode import unidecode
import pymupdf
from colorama import Fore, Back, Style, init
import difflib
import csv

def normalize_text(text):
    """Removes all whitespace, text gets lowercased. Unidecode removes unique symbols and replaces them with something that's in ASCII (fancy quotation mark ❜ -> ')"""
    return unidecode(text.lower()).split()

# makes colorama text coloring work
init()

while True:

    with open(input("Extracted CSV file path (drag and drop): "), encoding="utf-8") as f:
        extract_text = []
        for row in csv.DictReader(f):
            extract_text.append(row["text"])
        extract_text = normalize_text(" ".join(extract_text))

    with pymupdf.open(input("Original PDF file path (drag and drop): ")) as doc:  # open document
        pdf_text = normalize_text(" ".join([block[4] for page in doc for block in page.get_text("blocks", sort=True)]))

    seq_match = difflib.SequenceMatcher(None, pdf_text, extract_text, autojunk=False)

    for tag, i1, i2, j1, j2 in seq_match.get_opcodes():
        if tag == "equal":
            continue

        color_tags = ""
        if tag != "delete":
            color_tags = Fore.BLACK + Back.WHITE
        # print snippet from docs: https://docs.python.org/3/library/difflib.html#difflib.SequenceMatcher.get_opcodes
        print(color_tags + '{:7}   a[{}:{}] --> b[{}:{}] {!r:>8} --> {!r}'.format(
            tag, i1, i2, j1, j2, " ".join(pdf_text[i1:i2]), " ".join(extract_text[j1:j2])) + Style.RESET_ALL)

    print("\n\n\n\n\n")