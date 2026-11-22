"""
Helper to get exact Wikimedia direct URLs for African wildlife
"""
import urllib.request
import json

files = [
    ("cheetah.jpg", "File:Cheetah_(Acinonyx_jubatus)_female_2.jpg"),
    ("buffalo.jpg", "File:African_buffalo_(Syncerus_caffer_caffer)_male.jpg"),
    ("hyena.jpg", "File:Spotted_hyena_(Crocuta_crocuta).jpg"),
    ("warthog.jpg", "File:Common_warthog_(Phacochoerus_africanus)_female.jpg"),
    ("hippopotamus.jpg", "File:Hippopotamus_amphibius_in_Ngorongoro_Crater_01.jpg"),
    ("thomsons_gazelle.jpg", "File:Thomson's_gazelle_male.jpg"),
    ("ct_empty_savanna_grass.jpg", "File:Serengeti_Plains_dry_season.jpg"),
    ("ct_empty_acacia_twigs.jpg", "File:Acacia_tortilis_Serengeti.jpg")
]

headers = {'User-Agent': 'WildLensResearch/1.0'}
for local_name, wiki_file in files:
    api_url = f"https://en.wikipedia.org/w/api.php?action=query&titles={urllib.parse.quote(wiki_file)}&prop=imageinfo&iiprop=url&format=json"
    try:
        req = urllib.request.Request(api_url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())
            pages = data.get("query", {}).get("pages", {})
            for pid, pdata in pages.items():
                if "imageinfo" in pdata:
                    url = pdata["imageinfo"][0]["url"]
                    print(f"FOUND: '{local_name}': '{url}',")
                else:
                    print(f"NOT FOUND: {wiki_file}")
    except Exception as e:
        print(f"ERROR for {wiki_file}: {e}")
