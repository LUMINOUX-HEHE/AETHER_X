import urllib.request
urls = [
    "https://raw.githubusercontent.com/sujithps/Dictionary/master/Oxford%20English%20Dictionary.txt",
    "https://raw.githubusercontent.com/adambom/dictionary/master/dictionary.json",
    "https://raw.githubusercontent.com/wordset/wordset-dictionary/master/data/a.json",
    "https://raw.githubusercontent.com/dwyl/english-words/master/words_alpha.txt",
    "https://raw.githubusercontent.com/first20hours/google-10000-english/master/google-10000-english.txt",
]
for u in urls:
    try:
        d = urllib.request.urlopen(u, timeout=30).read()
        fn = u.split("/")[-1].replace("%20", "_")
        open(fn, "wb").write(d)
        print("ok", len(d), "->", fn)
    except Exception as e:
        print("fail", repr(e)[:60], u.split("/")[-1][:40])