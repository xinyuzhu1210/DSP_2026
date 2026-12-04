"The code is originally from source: https://arguswaikhom.medium.com/web-scraping-word-meaning-with-beautifulsoup-99308ead148a"
"This code is only slightly modified to scrape words from the Dutch dictionary website. The input words does not have to be case-sensitive."

import requests
from datetime import datetime
from bs4 import BeautifulSoup

def show_definitions(soup):
    definitions = soup.find_all('font', style="color:#000;font-size:10pt")
    list_def = []
    for i in definitions:
        list_def.append(i.text)

    return list_def


word_to_search = 'ergotherapie'
scrape_url = 'https://www.woorden.org/woord/' + word_to_search

headers = {"User-Agent": ""}
web_response = requests.get(scrape_url, headers=headers)

if web_response.status_code == 200:
    soup = BeautifulSoup(web_response.text, 'html.parser')

    if len(show_definitions(soup)) == 0:
        print('Woord niet gevonden! Probeer een ander woord.')
    else: 
        for i in show_definitions(soup):
            print(i)
else:
    print('Niet gelukt om een respons te krijgen...')