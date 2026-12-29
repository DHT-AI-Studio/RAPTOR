"""Check a migrated user on v0.5 the way the user meets it: through the gateway, with the user's own login.

Read-only. Calls the same gateway paths as the demo frontend (its nginx proxies /api/ and /health to the
gateway). Prints HTTP statuses and counts only: no token, file names or conversation text. The password is
asked for without echo.

    python3 check_as_user.py <frontend or gateway URL> <username> [video search keyword]

Exit 0 when every check passes. docs/RUNBOOK.md step 16 says what each check proves.
"""
import getpass
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter

if len(sys.argv) < 3:
    sys.exit(__doc__)
BASE, USERNAME = sys.argv[1].rstrip("/"), sys.argv[2]
QUERY = sys.argv[3] if len(sys.argv) > 3 else None
VIDEO = (".mp4", ".mov", ".mkv", ".avi", ".webm")


def call(method, path, token=None, data=None, form=False, raw=False, headers=None):
    h = dict(headers or {})
    if token:
        h["Authorization"] = f"Bearer {token}"
    body = None
    if data is not None:
        body = urllib.parse.urlencode(data).encode() if form else json.dumps(data).encode()
        h["Content-Type"] = "application/x-www-form-urlencoded" if form else "application/json"
    url = path if path.startswith(("http://", "https://")) else BASE + path
    if urllib.parse.urlsplit(url).scheme not in ("http", "https"):
        sys.exit(f"not an http(s) URL: {url.split('?')[0]}")
    req = urllib.request.Request(url, data=body, headers=h, method=method)
    try:
        # the scheme is checked above (http or https only), which is what bandit's B310 asks for
        with urllib.request.urlopen(req, timeout=120) as r:  # nosec B310
            content = r.read()
            return r.status, (content if raw else json.loads(content or b"null")), r.headers
    except urllib.error.HTTPError as e:
        return e.code, None, e.headers


def check(name, ok, detail):
    print(f"[{'OK ' if ok else 'BAD'}] {name}: {detail}")
    return bool(ok)


def main() -> int:
    results = []
    st, health, _ = call("GET", "/health")
    v = (health or {}).get("version")
    results.append(check("gateway /health", st == 200 and v, f"HTTP {st}, API version {v}"))
    api = f"/api/{v}"

    pw = getpass.getpass(f"{USERNAME}'s password: ")
    st, login, _ = call("POST", f"{api}/sso/login", data={"username": USERNAME, "password": pw}, form=True)
    del pw
    token = (login or {}).get("access_token")
    results.append(check("login (Keycloak)", st == 200 and token, f"HTTP {st}"))
    if not token:
        return 1

    st, c, _ = call("GET", f"{api}/asset/users/commits?page=1&page_size=100", token)
    commits = (c or {}).get("commits") or []
    results.append(check("upload history (commit_history)", st == 200 and commits,
                         f"HTTP {st}, total_count {(c or {}).get('total_count')}, first page {len(commits)}"))
    dates = sorted(str(x.get("upload_date", ""))[:10] for x in commits if x.get("upload_date"))
    if dates:
        print(f"      upload dates on this page: {dates[0]} .. {dates[-1]}")
    print(f"      statuses on this page: {dict(Counter(x.get('status') for x in commits))}")
    # a thumbnail exists only for an active asset (409 otherwise), and only a processed video has faces
    videos = [x for x in commits if x.get("status") == "active"
              and str(x.get("primary_filename", "")).lower().endswith(VIDEO)]
    print(f"      active videos on this page: {len(videos)}")

    if videos:
        path = "/".join(urllib.parse.quote(p) for p in videos[0]["asset_path"].split("/"))
        ver = urllib.parse.quote(videos[0]["version_id"])
        st, d, _ = call("GET", f"{api}/asset/filedownload/{path}/{ver}", token)
        url = ((d or {}).get("primary_file") or {}).get("url")
        results.append(check("download link (lakeFS, v0.4 version id)", st == 200 and url, f"HTTP {st}"))
        if url:
            st2, chunk, hd = call("GET", url, headers={"Range": "bytes=0-1023"}, raw=True)
            results.append(check("video bytes readable", st2 in (200, 206) and chunk,
                                 f"HTTP {st2}, {len(chunk or b'')} bytes, {hd.get('Content-Type') if hd else ''}"))
        st, img, hd = call("GET", f"{api}/asset/thumbnail/{path}/{ver}?second=1", token, raw=True)
        results.append(check("thumbnail", st == 200 and img,
                             f"HTTP {st}, {len(img or b'')} bytes, {hd.get('Content-Type') if hd else ''}"))
        tried, n = 0, {}
        for x in videos[:10]:                          # the first active video with faces, at most 10 tried
            tried += 1
            st, pp, _ = call("GET", f"{api}/identity/file/{urllib.parse.quote(x['version_id'])}/pending-persons",
                             token)
            pp = pp or {}
            n = {k: len(pp.get(k) or []) for k in ("unassigned_groups", "pending_identities", "active_identities")}
            if st != 200 or sum(n.values()):
                break
        results.append(check("faces of a video (face layer)", st == 200 and sum(n.values()) > 0,
                             f"HTTP {st}, video {tried} of {min(len(videos), 10)} tried, {n}"))
    else:
        results.append(check("an active video in the first 100 uploads", False, "none found"))

    st, ids, _ = call("GET", f"{api}/identity/identities?limit=1&offset=0", token)
    results.append(check("people (Identity)", st == 200 and (ids or {}).get("total"),
                         f"HTTP {st}, total {(ids or {}).get('total')}"))

    if QUERY:
        st, r, _ = call("POST", f"{api}/search/video_search", token, data={"query": QUERY, "top_k": 5})
        results.append(check("video search", st == 200 and (r or {}).get("total"),
                             f"HTTP {st}, total {(r or {}).get('total')}"))

    st, tl, _ = call("GET", f"{api}/memory/timeline?page=1&page_size=1", token)
    results.append(check("memory timeline (MemVID via gateway)", st == 200,
                         f"HTTP {st}, total {(tl or {}).get('total') if isinstance(tl, dict) else '?'}"))

    call("POST", f"{api}/sso/logout", token)
    print(f"\n{sum(results)}/{len(results)} checks OK")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
