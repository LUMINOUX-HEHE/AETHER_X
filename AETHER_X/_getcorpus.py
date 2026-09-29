import urllib.request
urls = [
    'https://www.gutenberg.org/files/1342/1342-0.txt',
    'https://www.gutenberg.org/files/11/11-0.txt',
    'https://www.gutenberg.org/files/84/84-0.txt',
    'https://www.gutenberg.org/files/2701/2701-0.txt',
]
txt = ''
for u in urls:
    try:
        d = urllib.request.urlopen(u, timeout=40).read().decode('utf-8', 'ignore')
        txt += d + '\n'
        print('ok', len(d), u)
    except Exception as e:
        print('fail', e, u)
open('corpus.txt', 'w', encoding='utf-8').write(txt)
print('total chars', len(txt))