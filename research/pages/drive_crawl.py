# Mirror a public ("anyone with the link") Drive folder tree: embeddedfolderview pages for listing, usercontent for files.
import os, re, sys, time, urllib.request
ROOT, OUT = sys.argv[1], sys.argv[2]
def get(url, tries=4):
    for t in range(tries):
        try: return urllib.request.urlopen(url, timeout=120).read()
        except Exception as e:
            if t == tries - 1: raise
            time.sleep(2 ** t)
def crawl(fid, path):
    h = get(f'https://drive.google.com/embeddedfolderview?id={fid}').decode('utf-8', 'replace')
    os.makedirs(path, exist_ok=True)
    for kind, i, name in re.findall(r'href="https://drive.google.com/(file/d|drive/folders)/([\w-]+)[^"]*".*?flip-entry-title">([^<]+)<', h, re.S):
        name = name.replace('&#39;', "'").replace('&amp;', '&')
        p = os.path.join(path, name)
        if kind == 'drive/folders':
            crawl(i, p)
        elif not os.path.exists(p):
            open(p, 'wb').write(get(f'https://drive.usercontent.google.com/download?id={i}&export=download'))
            print(p[len(OUT):], flush=True)
crawl(ROOT, OUT)
print('done')
