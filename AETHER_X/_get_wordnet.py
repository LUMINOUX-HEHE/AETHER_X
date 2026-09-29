import urllib.request
urls = [
    "https://raw.githubusercontent.com/globalwordnet/english-wordnet/main/src/ewn.xml",
    "https://wordnetcode.princeton.edu/3.0/WordNet-3.0.tar.gz",
    "https://raw.githubusercontent.com/extjwnl/extjwnl/master/src/main/resources/net/didion/jwnl/data/wordnet/version/3.0/data.noun",
]
for u in urls:
    try:
        d = urllib.request.urlopen(u, timeout=30).read()
        print("ok", len(d), u)
        fn = u.split("/")[-1]
        open(fn, "wb").write(d)
    except Exception as e:
        print("fail", repr(e)[:80], u)